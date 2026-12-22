"""Distributed continued pretraining and validation of the raw EM model."""

import fcntl
import math
import os
import time
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ..callbacks import log_training, log_validation
from ..datasets import Crops
from ..inference import reconstruct
from ..losses import flow_loss
from ..metrics import reconstruction_metrics
from ..models import VoxelDiT2, load_pixeldit2
from ..transforms import FINE, measured, observation, resample


def average(values):
    if dist.is_initialized():
        dist.all_reduce(values)
        values /= dist.get_world_size()
    return values


def _require_finite(tensors, device, what):
    # Reduce a single flag so a failing worker cannot leave peers waiting at a barrier.
    ok = torch.stack([torch.isfinite(t).all().to(device) for t in tensors]).all().int()
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise FloatingPointError(f"Non-finite {what}; previous checkpoint left intact")


def _learning_rate(step, peak, warmup, schedule_steps):
    # Extending a run must not rewind its cosine decay or restart its warmup.
    step = min(step, schedule_steps)
    progress = max(0, step - warmup) / max(1, schedule_steps - warmup)
    warm = min(1.0, step / max(1, warmup))
    return peak * warm * (0.55 + 0.45 * math.cos(math.pi * progress))


@torch.no_grad()
def validate(model, dataset, rank, device, writer, step, *, diffusion_steps):
    model.eval()
    if rank == 0:
        print(f"step={step} validation: {diffusion_steps} diffusion steps per volume", flush=True)
    world = dist.get_world_size() if dist.is_initialized() else 1
    for i, (name, _, _) in enumerate(dataset.groups):
        indices = dataset.validation_indices(i)
        scores = torch.zeros(len(indices), 7, device=device)
        for view in range(rank, len(indices), world):
            _, raw, spacing, observed = dataset[indices[view]]
            raw = raw.to(device)
            x1 = observation(raw, spacing, observed, dataset.side)
            pred = reconstruct(model, x1, observed, steps=diffusion_steps)
            metrics = reconstruction_metrics(x1, pred, raw, spacing)
            # Also exercise export conditions: no synthetic degradation or forward noise.
            native_input = resample(raw, spacing, FINE, (dataset.side,) * 3)
            y, target = measured(
                reconstruct(model, native_input, spacing, steps=diffusion_steps), raw, spacing
            )
            metrics["native_input/mae"] = (y - target).abs().mean()
            scores[view] = torch.stack(list(metrics.values()))
            if view == 0 and writer:
                panel = x1, pred
        if dist.is_initialized():
            dist.all_reduce(scores)
        if not torch.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite validation metrics for {name} at step {step}")
        if writer:
            row = dict(zip(metrics, scores.mean(0).tolist(), strict=True))
            log_validation(writer, step, name, row, *panel)
            print(
                f"step={step} {name} native " + " ".join(f"{k}={v:.4f}" for k, v in row.items()),
                flush=True,
            )
    model.train()


def train(cfg, device, rank, world, resume):
    out = Path(cfg["output"]).expanduser()
    last = out / "last.pt"
    with ExitStack() as run:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            # A separate torchrun has its own rank zero. Hold the lock until the writer closes.
            fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
            run.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another training job owns {out}") from exc
            if not resume and last.exists():
                raise FileExistsError(f"{last} exists: use --resume or choose a new output=...")
            if not resume and any(out.iterdir()):
                previous = out / "config.yaml"
                if (
                    not previous.is_file()
                    or OmegaConf.to_container(OmegaConf.load(previous)) != cfg
                ):
                    raise FileExistsError(f"Unrelated files in {out}; use a new output=...")
                print("No completed checkpoint; restarting from step 1.", flush=True)
        if resume:
            # Only rank zero holds the lock; all workers must restore or start together.
            nonempty = torch.tensor(rank == 0 and any(out.iterdir()), device=device)
            if world > 1:
                dist.broadcast(nonempty, src=0)
            resume = nonempty.item()
            if resume and not last.is_file():
                raise FileNotFoundError(
                    f"No checkpoint at {last}; refusing to restart in a nonempty directory. "
                    "If the first save was interrupted, retry without --resume."
                )
            if rank == 0 and not resume:
                print(f"--resume: {out} is empty; starting a new run at step 1.", flush=True)
        _fit(cfg, device, rank, world, last, resume, run)


def _fit(cfg, device, rank, world, last, resume, run):
    torch.manual_seed(cfg["seed"])
    train_set, val_set = Crops(cfg, True), Crops(cfg, False)
    manifest = {"train": list(train_set.manifest.items()), "val": list(val_set.manifest.items())}
    start = 0
    schedule_steps = cfg["steps"]
    if resume:
        state = torch.load(last, weights_only=True, mmap=True, map_location="cpu")
        if state.get("manifest") != manifest:
            raise ValueError("Missing or changed input manifest; cannot safely resume this run")
        for key in ("model", "crop", "batch_size", "seed", "datasets", "lr", "warmup"):
            if cfg[key] != state["config"][key]:
                raise ValueError(f"Resume config changed: {key}")
        # Checkpoints from before the sampler was configurable always used one step.
        saved_steps = state["config"].get("val_diffusion_steps", 1)
        if cfg["val_diffusion_steps"] != saved_steps:
            raise ValueError(
                f"Resume requires val_diffusion_steps={saved_steps} to keep validation comparable"
            )
        if state["world"] != world:
            raise ValueError("Resume with the original number of workers/GPU ranks")
        cfg = {**cfg, "init": state["config"]["init"]}
        schedule_steps = state.get("schedule_steps", state["config"]["steps"])
        start = state["step"]
        if start >= cfg["steps"]:
            raise ValueError(f"Already at step {start}; increase steps=... to continue")
    model = VoxelDiT2(**cfg["model"])
    if resume:
        model.load_state_dict(state["model"])
        if rank == 0:
            print(f"Resuming {last} at step {start}", flush=True)
    elif rank == 0:
        source = "scratch" if cfg["init"] is None else load_pixeldit2(model, cfg["init"])
        print(f"Initialization: {source}", flush=True)
    model.to(device)
    distributed = (
        DistributedDataParallel(model, gradient_as_bucket_view=True) if world > 1 else model
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], betas=(0.9, 0.99), fused=device.type == "cuda"
    )
    if resume:
        optimizer.load_state_dict(state["optimizer"])
        del state
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        out = last.parent
        purge = start + 1 if (out / "config.yaml").exists() else None
        OmegaConf.save(cfg, out / "config.yaml")
        writer = run.enter_context(SummaryWriter(str(out), purge_step=purge))
        print(
            f"VoxelDiT2 CPT | {sum(p.numel() for p in model.parameters()):,} parameters | "
            f"{cfg['crop']}³ | {world} ranks × {cfg['batch_size']} crops | {out}",
            flush=True,
        )
    indices = range(world * start + rank, world * cfg["steps"], world)
    batches = DataLoader(
        train_set,
        sampler=indices,
        batch_size=None,
        num_workers=cfg["workers"],
        pin_memory=device.type == "cuda",
    )
    last_log, clock = start, time.monotonic()
    stats = torch.zeros(3, device=device)
    for step, (_, raw, spacing, observed) in enumerate(batches, start + 1):
        lr = _learning_rate(step, cfg["lr"], cfg["warmup"], schedule_steps)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss, mae, seam = flow_loss(
            distributed,
            raw.to(device, non_blocking=True),
            spacing,
            observed,
            cfg["crop"],
            model.patch,
            cfg["seed"] + (step - 1) * world + rank,
        )
        _require_finite((loss,), device, f"loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        stats += torch.stack((loss.detach(), mae, seam))
        final = step == cfg["steps"]
        if final or step == start + 1 or step % cfg["log_every"] == 0:
            values = average(stats / (step - last_log)).tolist()
            elapsed = (time.monotonic() - clock) / (step - last_log)
            if writer:
                log_training(writer, step, values, lr)
                print(
                    f"step={step}/{cfg['steps']} loss={values[0]:.6f} native_mae={values[1]:.5f}"
                    f" lr={lr:.3g} {elapsed:.2f}s/step",
                    flush=True,
                )
            stats.zero_()
            last_log, clock = step, time.monotonic()
        if final or step % cfg["eval_every"] == 0:
            validate(
                model,
                val_set,
                rank,
                device,
                writer,
                step,
                diffusion_steps=cfg["val_diffusion_steps"],
            )
        if step == 1 or final or step % cfg["save_every"] == 0:
            moments = (
                value
                for slot in optimizer.state.values()
                for value in slot.values()
                if torch.is_tensor(value)
            )
            _require_finite(
                chain(model.state_dict().values(), moments),
                device,
                f"training state at step {step}",
            )
            if writer:
                temp = last.with_suffix(".pt.tmp")
                print(f"Saving {last} at step {step}...", flush=True)
                torch.save(
                    {
                        "step": step,
                        "schedule_steps": schedule_steps,
                        "world": world,
                        "config": cfg,
                        "manifest": manifest,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    temp,
                )
                temp.replace(last)
                writer.flush()
                print(f"Saved {last} at step {step}", flush=True)
            if world > 1:
                dist.barrier()
