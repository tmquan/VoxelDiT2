# VoxelDiT2 terminology

- **Native grid:** the original EM cells and their measured intensities.
- **Fine grid:** the 4 nm isotropic output. Its voxel values are estimates,
  not additional measurements.
- **Spacing:** physical distance between voxel centers, written as Z, Y, X in
  the configuration and HDF5 attributes.
- **Joint training:** learn reconstruction, foreground and medial scores from
  scratch with raw images and [paired native instance labels](DATASETS.md#label-pairs).
- **Support:** the fully covered native cells with valid EM and a known
  target for a given head. Unknown targets are excluded, not counted as zero.
- **Instance foreground:** one inside a labeled object; zero on known
  background and on its boundary.
- **Boundary:** instance voxels with a different known ID across a voxel face
  (scikit-image `find_boundaries` mode `inner`).
- **Medial score:** physical distance to the boundary divided by the local thickness, so
  it is one along the center line of an instance. It is a soft field, not a binary skeleton.
- **AR:** coarse-to-fine refinement. The same transformer passes a correction
  from the 16 nm grid to 8 nm and then 4 nm.
- **Patch halo:** extra voxels read and written on each side of a token's
  stride. Adjacent windows overlap by twice the halo.
- **Measurement correction:** adjust the reconstructed intensity so its cell
  averages match valid observations, subject to clipping and rounding.
- **Native consistency:** error after projecting a prediction back to the
  grid where the image was acquired. It cannot measure missing axial detail.
