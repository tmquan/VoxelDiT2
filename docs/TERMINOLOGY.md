# VoxelDiT2 terminology

- **Raw value** (`rawvalue`): the measured intensity of a native EM voxel.
- **Voxel value** (`voxvalue`): the intensity at a grid location. On the 4 nm
  output grid this is an estimate, not an additional measurement.
- **Spacing:** physical distance between voxel centers, written as Z, Y, X in
  the configuration and HDF5 attributes.
- **CPT:** continued pretraining from existing weights on unlabeled raw images.
  Use `--model.init=null` on a fresh `fit` to train from scratch.
- **SFT:** supervised fine-tuning of the reconstruction model with two additional
  outputs trained on [paired native instance labels](DATASETS.md#sft-label-pairs).
- **Instance foreground:** one inside an instance; zero on known background and on the
  boundary.
- **Boundary:** instance voxels with a different known ID across a voxel face
  (scikit-image `find_boundaries` mode `inner`).
- **Medial score:** physical distance to the boundary divided by the local thickness, so
  it is one along the center line of an instance. It is a soft field, not a binary skeleton.
- **AR:** coarse-to-fine refinement. The same transformer passes a correction
  from the 16 nm grid to 8 nm and then 4 nm.
- **Native consistency:** error after projecting a prediction back to the
  grid where the image was acquired. It cannot measure missing axial detail.

An **instance** is a labeled object; a **skeleton** describes its centerlines.
A **wire mesh** represents a surface using edges. A **Gaussian** can represent
a spatial intensity distribution. Neither reconstruction nor the two segmentation
scores directly assigns instance IDs.
