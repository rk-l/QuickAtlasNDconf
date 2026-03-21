"""Tests for smooth_resize: resize_annotation_smooth and interpolate_z_linear."""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.smooth_resize import resize_annotation_smooth, interpolate_z_linear


class TestResizeAnnotationSmooth:
    def _make_label_map(self, h=64, w=64):
        """Simple label map: left half = 10, right half = 20."""
        arr = np.zeros((h, w), dtype=np.int32)
        arr[:, : w // 2] = 10
        arr[:, w // 2 :] = 20
        return arr

    def test_preserves_ids(self):
        arr = self._make_label_map()
        out = resize_annotation_smooth(arr, (32, 32), [10, 20])
        unique = set(np.unique(out))
        assert unique <= {0, 10, 20}
        assert 10 in unique
        assert 20 in unique

    def test_output_shape(self):
        arr = self._make_label_map()
        out = resize_annotation_smooth(arr, (100, 50), [10, 20])
        assert out.shape == (100, 50)

    def test_empty_region_ids(self):
        arr = self._make_label_map()
        out = resize_annotation_smooth(arr, (32, 32), [])
        assert np.all(out == 0)

    def test_threshold_effect(self):
        arr = self._make_label_map()
        out_low = resize_annotation_smooth(arr, (32, 32), [10, 20], threshold=0.1)
        out_high = resize_annotation_smooth(arr, (32, 32), [10, 20], threshold=0.9)
        count_low = np.count_nonzero(out_low)
        count_high = np.count_nonzero(out_high)
        assert count_low >= count_high

    def test_single_id(self):
        arr = np.zeros((64, 64), dtype=np.int32)
        arr[10:50, 10:50] = 42
        out = resize_annotation_smooth(arr, (32, 32), [42])
        assert 42 in np.unique(out)


class TestInterpolateZLinear:
    def _make_slices(self, h=32, w=32):
        top = np.zeros((h, w), dtype=np.int32)
        top[:, :w // 2] = 10
        mid = np.zeros((h, w), dtype=np.int32)
        mid[:, :w // 2] = 10
        mid[:, w // 2:] = 20
        bot = np.zeros((h, w), dtype=np.int32)
        bot[:, w // 2:] = 20
        return [top, mid, bot]

    def test_output_shape(self):
        slices = self._make_slices()
        vol = interpolate_z_linear(slices, 10, [10, 20])
        assert vol.shape == (10, 32, 32)

    def test_endpoints_match(self):
        slices = self._make_slices()
        vol = interpolate_z_linear(slices, 10, [10, 20])
        np.testing.assert_array_equal(vol[0], slices[0])
        np.testing.assert_array_equal(vol[-1], slices[2])

    def test_mid_slice_at_center(self):
        slices = self._make_slices()
        vol = interpolate_z_linear(slices, 11, [10, 20])
        np.testing.assert_array_equal(vol[5], slices[1])

    def test_invert_reverses_order(self):
        slices = self._make_slices()
        vol_normal = interpolate_z_linear(slices, 10, [10, 20], invert=False)
        vol_invert = interpolate_z_linear(slices, 10, [10, 20], invert=True)
        np.testing.assert_array_equal(vol_normal[0], vol_invert[-1])

    def test_empty_region_ids(self):
        slices = self._make_slices()
        vol = interpolate_z_linear(slices, 5, [])
        assert np.all(vol == 0)

    def test_threshold_low(self):
        slices = self._make_slices()
        vol_low = interpolate_z_linear(slices, 10, [10, 20], threshold=0.1)
        vol_high = interpolate_z_linear(slices, 10, [10, 20], threshold=0.9)
        assert np.count_nonzero(vol_low) >= np.count_nonzero(vol_high)
