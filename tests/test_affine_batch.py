"""Tests for AffineTransform.extract_slices_batch."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.project_state import AffineParams
from src.transforms.affine import AffineTransform


def _make_volume():
    vol = np.zeros((50, 64, 64), dtype=np.float32)
    for z in range(50):
        vol[z, :, :] = z
    return vol


class TestExtractSlicesBatch:
    def test_batch_matches_single(self):
        vol = _make_volume()
        base = AffineParams(pos_x=32, pos_y=32, pos_z=0)
        z_vals = np.array([10.0, 25.0, 40.0])
        batch = AffineTransform.extract_slices_batch(
            vol, base, z_vals, (32, 32), is_annotation=False,
        )
        assert batch.shape == (3, 32, 32)
        for i, z in enumerate(z_vals):
            p = AffineParams(pos_x=32, pos_y=32, pos_z=float(z))
            single = AffineTransform.extract_slice(vol, p, (32, 32))
            np.testing.assert_allclose(batch[i], single, rtol=0, atol=1e-5)

    def test_batch_annotation_int32(self):
        vol = np.zeros((50, 64, 64), dtype=np.int32)
        vol[25, 20:44, 20:44] = 42
        base = AffineParams(pos_x=32, pos_y=32, pos_z=25)
        batch = AffineTransform.extract_slices_batch(
            vol, base, [25.0], (64, 64), is_annotation=True,
        )
        assert batch.shape == (1, 64, 64)
        assert 42 in batch[0]

    def test_empty_z(self):
        vol = _make_volume()
        base = AffineParams()
        batch = AffineTransform.extract_slices_batch(vol, base, [], (16, 16))
        assert batch.shape == (0, 16, 16)

    def test_monotonic_z_mean(self):
        vol = _make_volume()
        base = AffineParams(pos_x=32, pos_y=32, pos_z=0)
        z_vals = np.array([5.0, 30.0])
        batch = AffineTransform.extract_slices_batch(vol, base, z_vals, (32, 32))
        assert batch[0].mean() < batch[1].mean()

    def test_hires_params_same_fov_labels(self):
        """Dense sampling covers the same atlas labels as native (same FOV)."""
        vol = np.zeros((40, 80, 100), dtype=np.int32)
        vol[20, 30:50, 40:60] = 7
        vol[20, 38:43, 48:53] = 99
        p = AffineParams(pos_x=50, pos_y=40, pos_z=20, scale_x=1.0, scale_y=1.0)
        native = AffineTransform.extract_slice(vol, p, (80, 100), is_annotation=True)
        hi_p = AffineTransform.hires_params(p, (80, 100), (320, 400))
        hires = AffineTransform.extract_slice(vol, hi_p, (320, 400), is_annotation=True)
        assert set(np.unique(native)) == {0, 7, 99}
        assert set(np.unique(hires)) == {0, 7, 99}
        # Hi-res has finer stair steps: more boundary pixels for similar area
        assert (hires == 99).sum() > (native == 99).sum()
