"""Weights-only initialization for reconstruction CPT and joint fine-tuning."""

from pathlib import Path

import torch
from einops import reduce, repeat


def load_cpt(model, source):
    """Start SFT from a reconstruction checkpoint, never its optimizer or loop state."""
    source = Path(source).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Missing CPT initializer: {source}")
    ckpt = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    hp = ckpt.get("hyper_parameters", {})
    if "pytorch-lightning_version" not in ckpt or hp.get("segmentation", False):
        raise ValueError(f"{source}: expected a native reconstruction-only CPT checkpoint")
    # A different crop size is fine: the learned patch projection is independent of it.
    for key, value in {
        "patch": model.patch,
        "width": model.embed.out_features,
        "depth": len(model.patch_blocks),
        "heads": model.embed.out_features // model.head_dim,
        "ar": model.ar,
    }.items():
        if hp.get(key) != value:
            raise ValueError(f"Incompatible CPT architecture: {key}={hp.get(key)}")

    state = model.state_dict()
    weights = ckpt.get("state_dict", {})
    for key, param in state.items():
        if key.startswith("segmentation_heads."):
            continue
        weight = weights.pop(f"model.{key}", None)
        if (
            not torch.is_tensor(weight)
            or weight.shape != param.shape
            or not weight.is_floating_point()
        ):
            raise ValueError(f"Missing or incompatible CPT weight: {key}")
        if not torch.isfinite(weight).all():
            raise ValueError(f"Non-finite CPT weight: {key}")
        state[key] = weight
    if weights:
        raise ValueError(f"Unexpected CPT weights: {list(weights)[:3]}")
    if not model.embed.weight.is_meta:
        model.load_state_dict(state, strict=True)
    return source


def load_pixeldit2(model, source):
    source = Path(source).expanduser()
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing local weights: {source}. Set --model.init=/path/to/model.ckpt "
            "for CPT or --model.init=null to train from scratch."
        )
    # The fit hook runs after device placement; do not materialize unused EMA tensors on GPU.
    location = "meta" if model.embed.weight.is_meta else "cpu"
    ckpt = torch.load(source, weights_only=True, map_location=location, mmap=True)
    weights = {
        k.removeprefix("ema_denoiser."): v
        for k, v in ckpt.get("state_dict", {}).items()
        if k.startswith("ema_denoiser.")
    }
    if "s_embedder.proj.weight" not in weights:
        raise ValueError(
            f"{source} is not an EMA initializer. Resume with --ckpt_path .../last.ckpt."
        )
    patch, width = model.patch, model.embed.out_features
    kernel = weights["s_embedder.proj.weight"]
    if kernel.shape != (width, 3 * patch**2) or model.head_dim != 80:
        raise ValueError(
            "PixelDiT2 requires H/16 geometry. Use --model.init=null for a scratch model."
        )
    # A depth-constant grey stack should embed identically to a replicated RGB image.
    axes = dict(rgb=3, y=patch, x=patch)
    grey = reduce(kernel, "width (rgb y x) -> width y x", "sum", **axes)
    state = {
        "embed.weight": repeat(grey, "width y x -> width (z y x)", z=patch) / patch,
        "embed.bias": weights["s_embedder.proj.bias"],
        "context": weights["in_context_posemb"],
        "null": weights["y_embedder.embedding_table.weight"][-1:],
        "norm.weight": weights["final_layer.norm.weight"],
        "geometry.weight": torch.zeros_like(model.geometry.weight),
    }
    for key, value in weights.items():
        if key.startswith("patch_blocks."):
            state[key] = value
        elif key.startswith("t_embedder.mlp."):
            state[key.replace("t_embedder.mlp.", "time.")] = value
    for part in ("weight", "bias"):
        state[f"mod.{part}"] = weights[f"final_layer.adaLN_modulation.1.{part}"]
        rgb = weights[f"final_layer.linear.{part}"]
        plane = reduce(rgb, "(y x rgb) ... -> y x ...", "mean", **axes)
        # Start the new residual readout near identity, not with a 2D image in every plane.
        state[f"out.{part}"] = repeat(plane, "y x ... -> (z y x) ...", z=patch) * 0.01
    model.load_state_dict(state, strict=True)
    return source
