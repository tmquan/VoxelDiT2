import pytest

from voxeldit2.iso4nm.transforms import fine_grid


@pytest.fixture
def tiny_grids(monkeypatch):
    """Run synthetic CPU cases at reduced scale without relaxing the production grid policy."""
    monkeypatch.setattr(fine_grid, "GRID_SIDES", (8, 16, 24, 32, 48, 64))
