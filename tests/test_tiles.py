"""Compare the packed receptor tiles with the scalar tile-by-tile predicate."""

import numpy as np
import pytest

from shoal.engine import _TILE, _tiles


@pytest.mark.parametrize("cutoff", [8.0, 12.0])
def test_tile_neighbors_and_order(cutoff):
    """Include partial edge tiles and cross a temporary matrix boundary."""
    dims = np.array([36, 23, 30], np.int32)
    origin = np.array([-3.75, 1.25, 0], np.float32)
    spacing = np.float32(0.375)
    coords = np.random.default_rng(11).uniform(-25, 25, (1200, 3)).astype(np.float32)
    coords[:3] = origin
    coords[0, 0] -= cutoff
    coords[1, 0] -= cutoff + 0.001
    coords[2, 2] += cutoff + spacing * _TILE

    counts, offsets, ids = _tiles(coords, origin, dims, spacing, cutoff)
    np.testing.assert_array_equal(counts, (dims + _TILE - 1) // _TILE)
    assert offsets[0] == 0 and offsets[-1] == len(ids)
    assert offsets.dtype == ids.dtype == np.int32
    for tile, position in enumerate(np.ndindex(*counts[::-1])):
        start = np.array(position[::-1], np.int32) * _TILE
        low = origin + (start * spacing).astype(np.float32)
        high = origin + (np.minimum(start + _TILE, dims - 1) * spacing).astype(np.float32)
        delta = np.maximum(low - coords, coords - high).clip(min=0)
        expected = np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= cutoff**2 + 0.001)
        np.testing.assert_array_equal(ids[offsets[tile]:offsets[tile + 1]], expected)
