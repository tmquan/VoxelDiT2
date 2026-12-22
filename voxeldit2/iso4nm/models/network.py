"""A single voxel-space transformer, conditioned on flow time and physical pitch."""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..transforms import validate_grid
from .layers import Block, head_width, rotary_grid


def predict_clean(model, state, t, spacing):
    """Use the same bounded clean estimate for the loss and every reverse step."""
    with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=state.is_cuda):
        estimate = model(state, t, spacing)
    if estimate.shape != state.shape:
        raise ValueError(f"Prediction shape {estimate.shape} must match the input {state.shape}")
    # Do not turn numerical failures into apparently valid black or white voxels.
    return torch.where(torch.isfinite(estimate), estimate.clamp(0, 1), torch.nan)


def validate_crop(side, patch, ar):
    validate_grid(side)
    # Only the fine grid must tile exactly; pooling still needs whole groups of four.
    multiple = math.lcm(patch, 4) if ar else patch
    if patch < 1 or side % multiple:
        raise ValueError(f"crop must be divisible by {multiple}")


class VoxelDiT2(nn.Module):
    """Predict unconstrained voxel intensities from [B,1,D,H,W] flow states."""

    def __init__(self, patch, width, depth, heads, ar=False, checkpointing=False):
        super().__init__()
        if min(patch, depth) < 1:
            raise ValueError("Patch size and depth must be positive")
        self.patch = patch
        self.head_dim = head_width(width, heads)
        self.ar = ar
        self.checkpointing = checkpointing
        self.embed = nn.Linear(patch**3, width)
        self.time = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.geometry = nn.Linear(4, width, bias=False)
        self.null = nn.Parameter(torch.zeros(1, width))
        self.context = nn.Parameter(torch.randn(1, 32, width) * 0.02)
        self.patch_blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, patch**3)
        for layer in (self.geometry, self.mod, self.out):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def _refine(self, x, time, spacing, factor):
        patch, side = self.patch, x.size(-1)
        pad = -side % patch
        # Complete partial coarse patches at the high edges without shifting the grid origin.
        aligned = F.pad(x, (0, pad) * 3, mode="replicate") if pad else x
        grid = aligned.size(-1) // patch
        axes = dict(z=grid, y=grid, x=grid, pz=patch, py=patch, px=patch)
        voxels = rearrange(aligned, "b 1 (z pz) (y py) (x px) -> b (z y x) (pz py px)", **axes)
        tokens = self.embed(2 * voxels - 1)
        pitch = torch.cat([spacing / 4, spacing.new_full((len(spacing), 1), factor)], dim=1)
        context = self.null + self.geometry(pitch.log2())
        condition = rearrange(F.silu(time + context), "batch dim -> batch 1 dim")
        rotations = rotary_grid(grid, self.head_dim, x.device)
        for i, block in enumerate(self.patch_blocks):
            if i == len(self.patch_blocks) // 4:
                extra = self.context + rearrange(context, "batch dim -> batch 1 dim")
                tokens = torch.cat([extra.to(tokens.dtype), tokens], dim=1)
                rotations = F.pad(rotations, (0, 0, extra.size(1), 0), value=1)
            if self.training and self.checkpointing:
                tokens = checkpoint(block, tokens, condition, rotations, use_reentrant=False)
            else:
                tokens = block(tokens, condition, rotations)
        shift, scale = self.mod(F.silu(condition)).chunk(2, -1)
        patch_tokens = tokens[:, self.context.size(1) :]
        delta = self.out(self.norm(patch_tokens) * (1 + scale) + shift)
        delta = rearrange(delta, "b (z y x) (pz py px) -> b 1 (z pz) (y py) (x px)", **axes)
        return x + 0.5 * delta[..., :side, :side, :side].float()

    def forward(self, x, t, spacing):
        """Accept a shared scalar time and ZYX pitch, or one of each per batch item."""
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
        # EM uses t=1 for degraded, whereas the ImageNet prior uses t=1 for clean.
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
            pred = self._refine(state, time, spacing, factor)
            if factor != 1:
                correction = pred - base
        return pred
