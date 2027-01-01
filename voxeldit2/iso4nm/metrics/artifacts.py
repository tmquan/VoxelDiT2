"""Standalone held-out diagnostics; unsupported views never count as zero error."""

import torch
import torch.nn.functional as F

from ..transforms import FINE
from ..transforms.shifts import shift_errors


class ArtifactMetrics:
    """One fixed-size rank contribution per validation group, even for unlabeled shards."""

    keys = (
        "native_input/shift_mae",
        "foreground/shift_mae",
        "medial/shift_mae",
        "foreground/boundary_f1",
        *(
            f"{name}/{metric}_{axis}"
            for name in ("model", "corrected", "foreground", "medial")
            for metric in ("phase_cv", "mean_gradient")
            for axis in "zyx"
        ),
        *(f"{name}/cell_jump_{axis}" for name in ("model", "corrected") for axis in "zyx"),
    )

    def __init__(self, patch, device):
        if patch < 2:
            raise ValueError("Patch-phase diagnostics require a stride of at least two")
        self.patch = patch
        self.totals = torch.zeros(len(self.keys), 2, device=device)

    def _add(self, key, value, supported):
        self.totals[self.keys.index(key)] += torch.stack((value * supported, supported.float()))

    def means(self, totals):
        sums, counts = totals.unbind(1)
        return {
            key: sums[i] / count
            for i, (key, count) in enumerate(zip(self.keys, counts.tolist(), strict=True))
            if count
        }

    def shift(self, name, prediction, reference, origin, valid):
        errors, support = shift_errors(prediction, reference, origin, valid)
        self._add(f"{name}/shift_mae", errors[0], support[0])

    def gradients(self, name, field, valid, spacing=None):
        """Compare mean |difference| at each patch phase and across acquisition cells."""
        for dim, axis in enumerate("zyx", -3):
            line = field.movedim(dim, -1)
            mask = valid.movedim(dim, -1)
            pairs = mask[..., 1:] & mask[..., :-1]
            sums = (line.diff(dim=-1).abs() * pairs).sum((0, 1, 2, 3))
            counts = pairs.sum((0, 1, 2, 3))

            # An edge entering index i has phase i % stride. Index 0 has no predecessor.
            def phases(v):
                return F.pad(v, (1, 0)).reshape(-1, self.patch).sum(0)

            sizes = phases(counts)
            means = phases(sums) / sizes.clamp_min(1)
            cv = means.std(correction=0) / means.mean().clamp_min(1e-12)
            self._add(f"{name}/phase_cv_{axis}", cv, sizes.min() > 0)
            mean = sums.sum() / counts.sum().clamp_min(1)
            self._add(f"{name}/mean_gradient_{axis}", mean, counts.sum() > 0)

            if spacing is None or spacing[dim] <= FINE[dim]:
                continue
            # Fine-cell centres select acquisition bins even for fractional pitches.
            centres = torch.arange(line.size(-1), device=line.device, dtype=torch.float64) + 0.5
            bins = (centres * FINE[dim] / spacing[dim]).floor()
            face = bins[1:] != bins[:-1]
            outer = (counts * face).sum()
            inner = (counts * ~face).sum()
            cross = (sums * face).sum() / outer.clamp_min(1)
            within = (sums * ~face).sum() / inner.clamp_min(1)
            self._add(
                f"{name}/cell_jump_{axis}",
                cross / within.clamp_min(1e-12),
                (outer > 0) & (inner > 0) & (within > 0),
            )

    def boundary(self, native, target, keep):
        """Exact F1 of native foreground transitions across supported voxel faces."""
        pred, truth, valid = native[:, 0] >= 0.5, target[:, 0] >= 0.5, keep[:, 0]
        hits = total = 0
        for dim in (-3, -2, -1):
            mask = valid.movedim(dim, -1)
            both = mask[..., 1:] & mask[..., :-1]
            p = pred.movedim(dim, -1).diff(dim=-1) & both
            t = truth.movedim(dim, -1).diff(dim=-1) & both
            hits = hits + (p & t).sum()
            total = total + p.sum() + t.sum()
        self._add("foreground/boundary_f1", 2 * hits / total.clamp_min(1), total > 0)
