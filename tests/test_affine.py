"""Tests for AffineTransform.extract_slice."""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.project_state import AffineParams
from src.transforms.affine import AffineTransform


class TestExtractSlice:
    def _make_volume(self):
        """Small synthetic volume: value = z index."""
        vol = np.zeros((50, 64, 64), dtype=np.float32)
        for z in range(50):
            vol[z, :, :] = z
        return vol

    def test_output_shape(self):
        vol = self._make_volume()
        p = AffineParams(pos_x=32, pos_y=32, pos_z=25)
        out = AffineTransform.extract_slice(vol, p, output_shape=(32, 48))
        assert out.shape == (32, 48)

    def test_center_value(self):
        vol = self._make_volume()
        p = AffineParams(pos_x=32, pos_y=32, pos_z=25)
        out = AffineTransform.extract_slice(vol, p, output_shape=(64, 64))
        center = out[32, 32]
        assert abs(center - 25.0) < 1.0

    def test_annotation_mode(self):
        vol = np.zeros((50, 64, 64), dtype=np.int32)
        vol[25, :, :] = 42
        p = AffineParams(pos_x=32, pos_y=32, pos_z=25)
        out = AffineTransform.extract_slice(vol, p, output_shape=(64, 64), is_annotation=True)
        assert 42 in out

    def test_different_z(self):
        vol = self._make_volume()
        p1 = AffineParams(pos_x=32, pos_y=32, pos_z=10)
        p2 = AffineParams(pos_x=32, pos_y=32, pos_z=40)
        out1 = AffineTransform.extract_slice(vol, p1, output_shape=(32, 32))
        out2 = AffineTransform.extract_slice(vol, p2, output_shape=(32, 32))
        assert out1.mean() < out2.mean()


class TestHiresCoordinateConversion:
    """Verify that 25 µm → 10 µm coordinate scaling produces equivalent slices.

    A synthetic region is placed at the same physical location in both a 25 µm
    and a 10 µm volume. After scaling the AffineParams by factor=2.5 and
    extracting at the 25 µm output_shape, the two slices should agree.
    """

    def test_same_region_same_location(self):
        # 25 µm atlas: 100×64×80 voxels
        atlas_25 = np.zeros((100, 64, 80), dtype=np.int32)
        atlas_25[40:60, 20:44, 30:50] = 42

        # 10 µm atlas: 250×160×200 voxels (same physical volume)
        atlas_10 = np.zeros((250, 160, 200), dtype=np.int32)
        atlas_10[100:150, 50:110, 75:125] = 42

        p25 = AffineParams(pos_z=50.0, pos_y=32.0, pos_x=40.0,
                           scale_x=1.0, scale_y=1.0)
        factor = 25.0 / 10.0
        p10 = AffineParams(pos_z=50.0 * factor, pos_y=32.0 * factor,
                           pos_x=40.0 * factor,
                           scale_x=1.0 * factor, scale_y=1.0 * factor)

        ny, nx = 64, 80
        s25 = AffineTransform.extract_slice(atlas_25, p25, (ny, nx),
                                            is_annotation=True)
        s10 = AffineTransform.extract_slice(atlas_10, p10, (ny, nx),
                                            is_annotation=True)

        assert set(np.unique(s25)) <= {0, 42}
        assert set(np.unique(s10)) <= {0, 42}

        # Center pixel should match
        assert s25[ny // 2, nx // 2] == s10[ny // 2, nx // 2]

        # IoU of region 42 should be high (>0.85)
        mask_25 = s25 == 42
        mask_10 = s10 == 42
        intersection = np.count_nonzero(mask_25 & mask_10)
        union = np.count_nonzero(mask_25 | mask_10)
        iou = intersection / union if union > 0 else 0
        assert iou > 0.85, f"IoU too low: {iou:.4f}"

    def test_center_position_matches(self):
        """Verify the center of the slice maps to the same atlas position."""
        atlas_25 = np.zeros((100, 64, 80), dtype=np.float32)
        for z in range(100):
            atlas_25[z, :, :] = z
        atlas_10 = np.zeros((250, 160, 200), dtype=np.float32)
        for z in range(250):
            atlas_10[z, :, :] = z * 10.0  # value = physical µm

        # 25 µm: value at center should be pos_z * 25
        p25 = AffineParams(pos_z=50.0, pos_y=32.0, pos_x=40.0)
        factor = 2.5
        p10 = AffineParams(pos_z=50.0 * factor, pos_y=32.0 * factor,
                           pos_x=40.0 * factor,
                           scale_x=factor, scale_y=factor)

        s25 = AffineTransform.extract_slice(atlas_25, p25, (64, 80))
        s10 = AffineTransform.extract_slice(atlas_10, p10, (64, 80))

        center_25_um = s25[32, 40] * 25.0
        center_10_um = s10[32, 40]
        assert abs(center_25_um - center_10_um) < 30.0, \
            f"Center mismatch: 25µm={center_25_um:.1f} vs 10µm={center_10_um:.1f}"
