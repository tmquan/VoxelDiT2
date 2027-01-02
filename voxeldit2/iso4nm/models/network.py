"""A single voxel-space transformer, conditioned on flow time and physical pitch."""

import math
from itertools import product

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from ..transforms import validate_grid
from .layers import Block, head_width, rotary_grid


def predict_clean(model, state, t, spacing, *, return_segmentation=False):
    """Use the same bounded clean estimate for the loss and every reverse step."""
    if return_segmentation:
        estimate, logits = model(state, t, spacing, return_segmentation=True)
        if logits.shape != (len(state), 2, *state.shape[-3:]):
            raise ValueError("Expected foreground and medial logits on the fine grid")
    else:
        estimate = model(state, t, spacing)
    if estimate.shape != state.shape:
        raise ValueError(f"Prediction shape {estimate.shape} must match the input {state.shape}")
    # Do not turn numerical failures into apparently valid black or white voxels.
    clean = torch.where(torch.isfinite(estimate), estimate.clamp(0, 1), torch.nan)
    return (clean, logits) if return_segmentation else clean


def validate_crop(side, patch, ar):
    validate_grid(side)
    if patch < 1:
        raise ValueError("Patch size must be positive")
    # Only the fine grid must tile exactly; pooling still needs whole groups of four.
    multiple = math.lcm(patch, 4) if ar else patch
    if side % multiple:
        raise ValueError(f"crop must be divisible by {multiple}")


def _windows(x, stride, halo):
    """Token i covers [i*stride - halo, (i+1)*stride + halo) on each axis."""
    extra = -x.size(-1) % stride  # only a partial coarse patch needs high-side completion
    if halo or extra:
        x = F.pad(x, (halo, halo + extra) * 3, mode="replicate")
    width = stride + 2 * halo
    for axis in (2, 3, 4):
        x = x.unfold(axis, width, stride)
    return x.reshape(x.size(0), -1, width**3)


def _assemble(patches, grid, width, halo, side):
    """Fold Z, Y, X separately. At most two windows cover a voxel along each axis."""
    axes = dict(z=grid, y=grid, x=grid, d=width, h=width, w=width)
    if not halo:
        volume = rearrange(patches, "b (z y x) (d h w) -> b 1 (z d) (y h) (x w)", **axes)
    else:
        blocks = rearrange(patches.float(), "b (z y x) (d h w) -> b z d y h x w", **axes)
        overlap = 2 * halo
        phase = (torch.arange(overlap, device=patches.device, dtype=torch.float32) + 0.5) / overlap
        ramp = 1 - torch.cos(math.pi * phase)
        blend = ramp / (ramp + ramp.flip(0))
        for axis in (1, 2, 3):
            lines = blocks.movedim((axis, axis + 1), (-2, -1))
            shared = torch.lerp(lines[..., :-1, -overlap:], lines[..., 1:, :overlap], blend)
            middle = lines[..., :-1, overlap:-overlap]
            spans = torch.cat((middle, shared), -1).flatten(-2)
            # Single-window coverage has unit normalized weight, including at the two ends.
            left, right = lines[..., 0, halo:overlap], lines[..., -1, overlap:-halo]
            blocks = torch.cat((left, spans, right), -1).movedim(-1, axis)
        volume = blocks.unsqueeze(1)
    return volume[..., :side, :side, :side]


class VoxelDiT2(nn.Module):
    """Joint transformer with intensity, foreground and medial readouts."""

    def __init__(
        self,
        patch,
        width,
        depth,
        heads,
        ar=True,
        checkpointing=False,
        *,
        patch_halo=2,
        spatial_refinement=True,
    ):
        super().__init__()
        if min(patch, depth) < 1:
            raise ValueError("Patch size and depth must be positive")
        if type(patch_halo) is not int or not 0 <= 2 * patch_halo <= patch:
            raise ValueError("patch_halo must be an integer between zero and half the stride")
        if type(spatial_refinement) is not bool:
            raise ValueError("spatial_refinement must be boolean")
        self.patch = patch
        self.patch_halo = patch_halo
        self.window = patch + 2 * patch_halo
        self.head_dim = head_width(width, heads)
        self.ar = ar
        self.embed = nn.Linear(self.window**3, width)
        self.time = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.geometry = nn.Linear(4, width, bias=False)
        self.null = nn.Parameter(torch.zeros(1, width))
        self.context = nn.Parameter(torch.randn(1, 32, width) * 0.02)
        self.patch_blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        if checkpointing:
            self.enable_gradient_checkpointing()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, self.window**3)
        self.segmentation_heads = nn.ModuleDict(
            {name: nn.Linear(width, self.window**3) for name in ("foreground", "medial")}
        )
        self.refiner = nn.Parameter(torch.zeros(1, 1, 3, 3, 3)) if spatial_refinement else None
        for layer in (self.geometry, self.mod, self.out):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def enable_gradient_checkpointing(self):
        # Lightning can call configure_model more than once on the same instance.
        for i, block in enumerate(self.patch_blocks):
            if isinstance(block, Block):
                self.patch_blocks[i] = checkpoint_wrapper(block)

    def fine_readout(self, patches, grid, side):
        field = _assemble(patches, grid, self.window, self.patch_halo, side)
        if self.refiner is None:
            return field
        # Share the kernel across heads without mixing their fields.
        kernel = self.refiner
        padded = F.pad(field.float(), (1,) * 6, mode="replicate")
        if torch.compiler.is_compiling():
            # Inductor fuses the 27 taps and their gradients for this single-channel stencil.
            return field + sum(
                kernel[0, 0, i, j, k] * padded[..., i : i + side, j : j + side, k : k + side]
                for i, j, k in product(range(3), repeat=3)
            )
        with torch.autocast("cuda", enabled=False):
            return field + F.conv3d(padded, kernel)

    def _refine(self, x, time, spacing, factor, *, return_segmentation=False):
        patch, side = self.patch, x.size(-1)
        grid = (side + patch - 1) // patch
        tokens = self.embed(_windows(2 * x - 1, patch, self.patch_halo))
        pitch = torch.cat([spacing / 4, spacing.new_full((len(spacing), 1), factor)], dim=1)
        context = self.null + self.geometry(pitch.log2())
        condition = rearrange(F.silu(time + context), "batch dim -> batch 1 dim")
        rotations = rotary_grid(grid, self.head_dim, x.device)
        for i, block in enumerate(self.patch_blocks):
            if i == len(self.patch_blocks) // 4:
                extra = self.context + rearrange(context, "batch dim -> batch 1 dim")
                tokens = torch.cat([extra.to(tokens.dtype), tokens], dim=1)
                rotations = F.pad(rotations, (0, 0, extra.size(1), 0), value=1)
            tokens = block(tokens, condition, rotations)
        shift, scale = self.mod(F.silu(condition)).chunk(2, -1)
        patch_tokens = tokens[:, self.context.size(1) :]
        features = self.norm(patch_tokens) * (1 + scale) + shift

        def readout(head):
            patches = head(features)
            if factor != 1:
                return _assemble(patches, grid, self.window, self.patch_halo, side)
            return self.fine_readout(patches, grid, side)

        reconstruction = x + 0.5 * readout(self.out).float()
        if return_segmentation:
            logits = torch.cat([readout(head) for head in self.segmentation_heads.values()], dim=1)
            return reconstruction, logits
        return reconstruction

    def forward(self, x, t, spacing, *, return_segmentation=False):
        """By default return only reconstruction; joint output adds [B, 2, Z, Y, X] logits."""
        if x.ndim != 5 or x.size(1) != 1 or len(set(x.shape[-3:])) != 1:
            raise ValueError("Expected single-channel cubes [batch, 1, z, y, x]")
        batch, side = x.size(0), x.size(-1)
        validate_crop(side, self.patch, self.ar)
        spacing = torch.as_tensor(spacing, dtype=torch.float32, device=x.device)
        if spacing.shape not in ((3,), (1, 3), (batch, 3)):
            raise ValueError(
                f"Expected ZYX spacing [3], [1, 3] or [{batch}, 3], got {spacing.shape}"
            )
        spacing = spacing.expand(batch, 3)
        t = torch.atleast_1d(torch.as_tensor(t, dtype=torch.float32, device=x.device))
        if t.ndim == 1:
            t = rearrange(t, "batch -> batch 1")
        if t.shape not in ((1, 1), (batch, 1)):
            raise ValueError(f"Expected scalar time or one time per sample (batch={batch})")
        # Embed progress from the degraded observation (t=1) toward the clean endpoint.
        phase = (1 - t) * torch.exp(torch.arange(128, device=x.device) * (-math.log(10) / 128))
        time = self.time(torch.cat([phase.cos(), phase.sin()], dim=-1))
        correction = None
        factors = (4, 2, 1) if self.ar else (1,)
        for factor in factors:
            base = F.avg_pool3d(x, factor) if factor != 1 else x
            state = base
            if correction is not None:
                # Transfer only the previous prediction's correction, retaining measured detail.
                state = base + F.interpolate(
                    correction, scale_factor=2, mode="trilinear", align_corners=False
                )
            if factor == 1:
                return self._refine(
                    state, time, spacing, factor, return_segmentation=return_segmentation
                )
            correction = self._refine(state, time, spacing, factor) - base
