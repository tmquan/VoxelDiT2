"""VoxelDiT2 rotary attention and modulated transformer blocks."""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def head_width(width, heads):
    # One rotary pair per axis needs at least six channels, rounded to groups of four.
    if heads < 1 or width < 8 * heads or width % (4 * heads):
        raise ValueError(
            "Each attention head needs at least 8 channels, divisible by 4 for 3D RoPE"
        )
    return width // heads


def rotary_grid(side, dim, device):
    head_width(dim, 1)
    # Retain the 2D checkpoint's alternating X/Y pairs; route every third pair to Z.
    pos = torch.linspace(0, 16, side, device=device)
    xyz = torch.stack(torch.meshgrid(pos, pos, pos, indexing="ij")[::-1], -1).reshape(-1, 3)
    pair = torch.arange(dim // 2, device=device)
    axes = torch.where(pair % 3 == 2, 2, pair % 2)
    phase = xyz[:, axes] * 10000.0 ** (-4 * (pair // 2) / dim)
    return torch.polar(torch.ones_like(phase), phase)


def rotate(x, rotations):
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * rotations).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.proj = nn.Linear(width, width)

    def forward(self, x, rotations):
        q, k, v = rearrange(self.qkv(x), "b n (s h d) -> s b h n d", s=3, h=self.heads)
        q = rotate(self.q_norm(q), rotations).to(v.dtype)
        k = rotate(self.k_norm(k), rotations).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(rearrange(out, "b h n d -> b n (h d)"))


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = 8 * width // 3
        self.w1 = nn.Linear(width, inner, bias=False)
        self.w2 = nn.Linear(inner, width, bias=False)
        self.w3 = nn.Linear(width, inner, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(width, eps=1e-6)
        self.norm2 = nn.RMSNorm(width, eps=1e-6)
        self.attn = Attention(width, heads)
        self.mlp = SwiGLU(width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, tokens, condition, rotations):
        a, b, g, c, d, h = self.adaLN_modulation(condition).chunk(6, -1)
        tokens = tokens + g * self.attn(self.norm1(tokens) * (1 + b) + a, rotations)
        return tokens + h * self.mlp(self.norm2(tokens) * (1 + d) + c)
