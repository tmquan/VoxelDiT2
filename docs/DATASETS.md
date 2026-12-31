# Datasets

## Inputs for continued pretraining

The `data.datasets` section of the [training configuration](../configs/iso4nm_cpt.yaml)
defines the split. Each group is a subdirectory under `data.data_root`.
Only raw images are used for CPT. [SFT](#sft-label-pairs) adds supervision on the
same splits:

- `SNEMI3D/` (30, 6, 6 nm): train on the large contrast-corrected Kasthuri
  crop, excluding any crop touching sections `[1049, 1305)`. Validate on
  AC3 and AC4 contrast-corrected images.
- `CREMI3D/` (40, 4, 4 nm): train on A, B and padded A+, B+; validate on C
  and padded C+.
- `MICRONS/` (40, 8, 8 nm): train on eleven listed volumes; hold out
  `x70000_y90000` for validation.
- `FIB-SEM/` (4, 4, 4 nm): use [separate Z regions](#fib-sem-splits) of the
  Janelia mouse cortex and fly fan-shaped body as training and validation targets.

Each EM file must contain a nonempty uint8 `main[Z,Y,X]` image. Spacings
are in **ZYX** order. `resolution_zyx_nm` and `voxel_size_nm_zyx`, if present,
must agree with the configuration. For `raw.h5`, an optional `raw.h5.norm.json`
containing `{"min": 0, "max": 255}` sets the intensity range. Narrower ranges
clip values outside the interval. `python -m voxeldit2.train fit -c configs/iso4nm_cpt.yaml --check`
reports the number clipped in a small central sample of each volume.

For custom file patterns each pattern must match. Exact validation paths are
removed from training matches within a group. If two remaining paths point
to the same file across splits, even through links or different dataset
groups, setup fails. Keep the same raw files and sidecars throughout a run.
Resume checks relative paths, shapes, spacings and intensity bounds, not file
contents. Moving the whole collection to another `--data.data_root` is supported.

`--check` probes every training file and the exact fixed validation crops.
A crop needs more than 70% nonzero voxels and a raw standard deviation above
2. Center-sample clipping counts are reported separately from this tissue check.

The [source inventory](DATASETS.csv) includes additional images and annotation
metadata in **XYZ** order. Its source splits are not the CPT split. The notes
below document tissue overlap and optional labels, not extra training inputs.

## SFT label pairs

[iso4nm_sft.yaml](../configs/iso4nm_sft.yaml) names each `raw` and `label`
file under `data.label_pairs`, relative to `data.data_root`. Labels must be
integer instance IDs in `main[Z,Y,X]`, registered to their native EM volume.
The loader checks shape, available registration attributes and file aliases.
`--check` reports sampled support separately for each head. When registration
attributes are missing, ensure alignment before adding the pair.

- **Train (13 pairs):** CREMI A/B and eleven MICrONS volumes. The local
  `_v1300_segmentation.h5` files contain supplied annotations, not independently
  verified ground truth. The source inventory predates some of these pairs.
- **Validate (4 pairs):** CREMI C, MICrONS `x70000_y90000_z17000`, and
  SNEMI AC3/AC4 contrast-corrected images. Do not add the duplicate SNEMI
  training image of AC4 to this split.
- Both FIB-SEM sources, CREMI plus volumes and the large unlabeled Kasthuri
  image contribute only reconstruction loss. Labels are never model inputs.

For a paired crop, the CPU loader screens the image and reads labels only for
the accepted location, with a 128 nm halo rounded up per axis and clipped at
volume and split limits. It applies the same permutations, flips and rotations
to EM, masks and both targets. It transfers compact native targets, without
storing full-volume target maps. Instance IDs never pass through floating point.
With `data.gpu_targets: true` the workers transfer the label IDs instead, and
each rank computes the same two targets on its GPU with cuCIM.

`scripts/precompute_targets.py` stores both targets for every labeled volume
below 1 G voxels under `data.target_cache`. The loader then crops them like the
EM, with no distance transform during training. A stored volume sees all of
itself instead of a crop with a halo, so thick instances near a crop face are
no longer cut. Volumes that are larger, or that have an `exclude_z` holdout,
keep their targets on the fly.

**Instance foreground** is one inside an instance and zero everywhere else
that is known: on background, and on the boundary, which is every instance
voxel with a different known ID among its six face neighbors. Over known IDs
the boundary equals scikit-image's
`find_boundaries(ids, connectivity=1, mode="inner", background=0)`, so two
touching instances are separated by a zero on each side of their shared face.
Negative IDs and unsigned all-ones sentinels are unknown. Zero is background
for SNEMI, CREMI and MICrONS (`zero_is_background: true`); without that flag
zero is unknown. Unknown IDs and their adjacent interfaces are excluded, not
treated as zeros.

**Soft distance to boundary** uses Euclidean distance in nanometres, divided
by the local thickness: the radius of the largest ball inside the instance
that covers the voxel. The thickness is tested on 96 radii per crop and
interpolated between them, before trimming the halo. The score is one along the center line of every instance,
thin branches included, and zero wherever the foreground target is zero.
Voxels whose nearest interface is unknown are excluded from medial
supervision. Neither head treats the crop faces as membranes.

Both losses exclude incomplete native cells, black EM and real defects.
Synthetic input gaps leave the original labels supervised. The validation
metrics measure agreement at the native annotation spacing, not 4 nm axial accuracy.

## FIB-SEM splits

The two sources under `data/FIB-SEM/` contain contrast-inverted uint8 `main`
images at native 4 nm spacing. Each source window maps linearly to 255–1
with clipping; source zero remains zero.

- [Mouse cerebral cortex](https://doi.org/10.25378/janelia.28754702) (CellMap
  Project Team et al., CC BY 4.0): `jrc_mus-cortex-3/jrc_mus-cortex-3.h5`
  contains the full 5910 × 6395 × 6351 `recon-1/em/fibsem-int16/s0` grid.
  Intensity window: 872–1330.
- [Fly fan-shaped body](https://doi.org/10.25378/janelia.13114529) (Xu et al.,
  CC BY 4.0): `jrc_fly-fsb-1/jrc_fly-fsb-1_center_6144.h5` contains the central
  6144³ crop of `recon-1/em/fibsem-uint16/s0`, starting at ZYX voxel
  `(2566, 3978, 2628)`. Intensity window: 1724–4671.

Each acquisition uses local Z sections `[0, 4608)` for `train.h5` and
`[5120, depth)` for `val.h5` (790 mouse sections and 1024 fly sections).
The 512 intervening sections (2.048 µm) are unused. These are spatial
holdouts within each acquisition, not independent specimens.

Keep each pair of virtual views beside its source. They reference it by
relative path and store no extra voxels. Run the corresponding command once
per acquisition missing its views; existing files are never overwritten:

```bash
PYTHONPATH="$(pwd)" python scripts/split_fibsem.py jrc_mus-cortex-3
PYTHONPATH="$(pwd)" python scripts/split_fibsem.py jrc_fly-fsb-1
```

## Section defects

CPT and export inspect the original uint8 Z sections before clipping. A pixel
at or below the normalization floor is a candidate. With a zero floor,
an abrupt drop below one third of a neighbouring section's intensity is also
a candidate. A 5 × 5 XY neighbourhood containing at least 80% candidates
identifies a coherent defect for crop rejection, input filling and correction.
This is a heuristic for dark dropouts, not a detector for all acquisition artifacts.

The supervision mask is stricter: even a single black voxel in the original
normalized target is excluded from reconstruction loss and scoring. This
includes legitimate tissue clipped to black, so check the normalization bounds
and TensorBoard validity rows when adding a new source. Synthetic input gaps
do not change this mask.

Training retries a crop if more than 25% of any section or more than 5% of
the crop is invalid. It tries up to 64 locations in the same source, always
honoring the holdout. Validation tries up to 16 deterministic locations and
requires fully covered target cells with at least one valid 3 × 3 × 3 SSIM
window. An empty target cannot score as perfect reconstruction.

The loader carries the physical section axis and validity mask through the
same permutations, quarter-turns and flips as the image. This also works when
the pitches are equal. Defects are excluded from supervision and scoring,
not replaced with artificial targets. Model inputs use the mean of the available
adjacent sections at a missing location, or 0.5 if neither neighbour is valid.
The HDF5 files and normalization sidecars are never modified.

## Reconstruction coordinates

Export retains array order. `resolution_zyx_nm` gives positive output pitches;
`source_shape_zyx` and `source_spacing_zyx_nm` describe the input. Source
identification and `orientation` are retained where available. Native box,
offset, pyramid level and crop indices have a `source_` prefix.

For the known AC3/AC4 reversal conventions and numeric XYZ offsets,
`origin_zyx_nm` is the outer edge of the first stored cell and
`voxel_step_zyx_nm` is the signed output pitch. The center of cell `i`
is `origin + (i + 0.5) * voxel_step`. Unknown orientations stay as text.
If the source supplies no origin or bounding box, no global origin is inferred.
`cropped_region_offset_zyx` and `cropped_region_shape_zyx` on the output
cover every fine cell intersecting the source crop.

## SNEMI3D and Kasthuri coordinates

Files live in `data/SNEMI3D/` (not tracked by git), HDF5 key `main`, array order (z, y, x), uint8
images. Image files are tagged by contrast: `_em_` = uncorrected intensities from BossDB
`Kasthuri/em/images` (slice-mean brightness steps by a median ~15-17 grey levels between neighbouring slices, max ~80);
`_cc_` = contrast-corrected `kasthuri2015/em/cc` (flat per-slice brightness). Label files carry no
tag and pair with both versions. Coordinates are 6 nm voxels in the Kasthuri et al. (2015) volume as
served by BossDB; z is the slice index of the named layer. x and y ranges below are half-open
`[start, end)`; the AC3/AC4 z ranges list the first and last slice (inclusive), the cylinder and
cropping z are `[start, start + depth)`.

| Name | Image | Labels |
|---|---|---|
| AC3_em | `AC3_em_inputs.h5` | `AC3_labels.h5` |
| AC4_em | `AC4_em_inputs.h5` | `AC4_labels.h5` |
| AC3_cc | `AC3_cc_inputs.h5` | `AC3_labels.h5` |
| AC4_cc | `AC4_cc_inputs.h5` | `AC4_labels.h5` |
| SNEMI3D train | `train_em_inputs.h5` | `train_labels.h5` |
| SNEMI3D test | `test_em_inputs.h5` | none |
| Kasthuri cylinder (cc) | `neurons_cc_5000x2900x300_x3000_y7200_z950_volume.h5` | `neurons_5000x2900x300_x3000_y7200_z950_segmentation.h5` |
| Kasthuri cropping (cc) | `neurons_cc_5904x4816x1848_x2512_y4432_z0_volume.h5` | none |

`images` and `cc` are the same sections with the same x/y, but `cc` z = `images` z + 2 (the paper's
AC3/AC4 bounding boxes use the `cc` numbering). Within that mapping the residual offset is under one
6 nm voxel (the two layers were downsampled on grids about half a voxel apart).

- **AC3**: x 5472-6496, y 8712-9736, `images` z 1153-1252 / `cc` z 1155-1254 (the top 100 of AC3's
  256 slices), stored in reverse slice order. `AC3_em` is identical to SNEMI3D `test_em_inputs.h5`; its
  slice 89 is a near-copy of slice 90 rather than the real section. `AC3_cc` slice 89 is the real
  section, and the labels fit it better.
- **AC4**: x 4400-5424, y 5440-6464, `images` z 1097-1196 / `cc` z 1099-1198, stored with z, y and x
  all reversed. `AC4_em` is identical to BossDB `Kasthuri/ac4/em` (same flips); labels equal
  `Kasthuri/ac4/neuron` up to a one-to-one relabel.
- **SNEMI3D train / test**: the original challenge files. `test_em_inputs.h5` is identical to
  `AC3_em_inputs.h5`. `train_em_inputs.h5` equals `AC4_em_inputs.h5` except slice 33 (a near-copy of
  slice 34), and `train_labels.h5` is `AC4_labels.h5` with wider background borders (15 % vs 10 %).
- **Kasthuri cylinder**: offset (x, y, z) = (3000, 7200, 950) in `kasthuri2015/em/cc`. Labels are a
  crop of `kasthuri2015/em/3cylneuron_v1`; labels cover ~42 % of voxels (8-64 % per slice) and every
  slice has some. The image matches `cc` at that offset with NCC 0.995 (mean |diff| 2.6 grey levels), not byte-for-byte;
  its `.norm.json` max is 251, but the data reaches 255, so the norm does not cover values 252-255.
- **Kasthuri cropping**: largest crop with tissue in every voxel across all slices of
  `kasthuri2015/em/cc`: x 2512-8416, y 4432-9248, z 0-1848. Raw only, stored uncompressed with
  (16, 256, 256) chunks. Slice 432 has a section defect (a ~0.6 % black blob near x 4450-5070,
  y 580-975 in crop coordinates).
