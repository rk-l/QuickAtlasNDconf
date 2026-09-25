"""Tests for smooth_resize: resize_annotation_smooth and interpolate_z_linear."""

import numpy as np
import pytest
import cv2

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

    def test_soften_sigma_preserves_ids(self):
        arr = self._make_label_map()
        out = resize_annotation_smooth(
            arr, (64, 64), [10, 20], soften_sigma=1.0,
        )
        assert set(np.unique(out)) <= {0, 10, 20}
        assert 10 in out and 20 in out


class TestSoftenLabelBoundaries:
    def test_same_size_ids(self):
        from src.utils.smooth_resize import soften_label_boundaries
        arr = np.zeros((64, 64), dtype=np.int32)
        arr[:, :32] = 10
        arr[:, 32:] = 20
        out = soften_label_boundaries(arr, sigma=1.0)
        assert out.shape == arr.shape
        assert set(np.unique(out)) <= {0, 10, 20}

    def test_sigma_zero_is_copy(self):
        from src.utils.smooth_resize import soften_label_boundaries
        arr = np.zeros((16, 16), dtype=np.int32)
        arr[4:12, 4:12] = 7
        out = soften_label_boundaries(arr, sigma=0.0)
        np.testing.assert_array_equal(out, arr)


class TestVectorSmoothLabels:
    def test_preserves_ids(self):
        from src.utils.smooth_resize import vector_smooth_labels
        arr = np.zeros((64, 64), dtype=np.int32)
        arr[:, :32] = 10
        arr[:, 32:] = 20
        out = vector_smooth_labels(arr, simplify_px=1.5)
        assert set(np.unique(out)) <= {0, 10, 20}
        assert 10 in out and 20 in out

    def test_selected_only(self):
        from src.utils.smooth_resize import vector_smooth_labels
        arr = np.zeros((64, 64), dtype=np.int32)
        arr[:, :20] = 10
        arr[:, 20:40] = 20
        arr[:, 40:] = 30
        out = vector_smooth_labels(arr, region_ids=[10, 20], simplify_px=2.0)
        assert 30 in out  # untouched
        assert set(np.unique(out)) <= {0, 10, 20, 30}

    def test_no_gaps_inside_original_union(self):
        from src.utils.smooth_resize import vector_smooth_labels
        arr = np.zeros((64, 64), dtype=np.int32)
        arr[:, :32] = 10
        arr[:, 32:] = 20
        out = vector_smooth_labels(arr, simplify_px=8.0)
        union = arr != 0
        assert np.all(out[union] != 0)
        assert np.all(out[~union] == 0)


class TestVectorResizeLabels:
    def test_upsample_shape_and_ids(self):
        from src.utils.smooth_resize import vector_resize_labels
        arr = np.zeros((32, 32), dtype=np.int32)
        arr[8:24, 8:24] = 7
        out = vector_resize_labels(arr, (128, 128), region_ids=[7], simplify_px=1.0)
        assert out.shape == (128, 128)
        assert 7 in out
        # Should fill more than a tiny NEAREST blob relative to area scale
        assert (out == 7).sum() > (arr == 7).sum() * 10

    def test_smoother_than_nearest_on_disk(self):
        """Vector upsample of a disk has shorter perimeter than NEAREST stairs."""
        from src.utils.smooth_resize import vector_resize_labels
        import cv2
        yy, xx = np.ogrid[:48, :48]
        arr = (((yy - 23.5) ** 2 + (xx - 23.5) ** 2) <= 14.0 ** 2).astype(np.int32) * 5
        near = cv2.resize(arr, (192, 192), interpolation=cv2.INTER_NEAREST)
        vec = vector_resize_labels(arr, (192, 192), [5], simplify_px=1.0)

        def perimeter(lab, rid):
            m = (lab == rid).astype(np.uint8)
            return int((m - cv2.erode(m, np.ones((3, 3), np.uint8))).sum())

        assert 5 in vec
        assert perimeter(vec, 5) < perimeter(near, 5)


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


class TestQuickniiBilinearOverlay:
    def test_shape_and_differs_from_nearest_rgb(self):
        from src.utils.smooth_resize import (
            colorize_labels_rgb, quicknii_bilinear_overlay,
        )
        lab = np.zeros((40, 40), dtype=np.int32)
        lab[:, :20] = 1
        lab[:, 20:] = 2
        colors = {1: (255, 0, 0), 2: (0, 0, 255)}
        color_of = lambda r: colors[r]
        near = cv2.resize(
            colorize_labels_rgb(lab, color_of), (160, 160),
            interpolation=cv2.INTER_NEAREST,
        )
        bi = quicknii_bilinear_overlay(lab, (160, 160), color_of)
        assert bi.shape == (160, 160, 4)
        assert not np.array_equal(bi[..., :3], near)
        # Blend band at the vertical partition
        assert np.any((bi[:, 78:82, :3] > 0) & (bi[:, 78:82, :3] < 255))

    def test_outer_alpha_is_not_voxel_stairs(self):
        from src.utils.smooth_resize import quicknii_bilinear_overlay
        lab = np.zeros((32, 32), dtype=np.int32)
        lab[8:24, 8:24] = 1
        # L-shaped voxel notch on the outer edge
        lab[8:12, 20:24] = 0
        color_of = lambda r: (0, 200, 80)
        rgba = quicknii_bilinear_overlay(lab, (128, 128), color_of, outer_simplify_px=2.0)
        near_u = cv2.resize(
            (lab != 0).astype(np.uint8) * 255, (128, 128),
            interpolation=cv2.INTER_NEAREST,
        )
        a = rgba[..., 3]
        # Smooth alpha should differ from a hard NEAREST silhouette
        assert a.shape == near_u.shape
        assert float(np.mean(np.abs(a.astype(np.float32) - near_u))) > 2.0
        # Anti-aliased band exists
        assert np.any((a > 8) & (a < 248))


class TestSmoothOutlineRgba:
    def test_aa_not_manhattan_only(self):
        from src.utils.smooth_resize import smooth_outline_rgba, labels_to_outline
        lab = np.zeros((80, 80), dtype=np.int32)
        # diagonal-ish parallelogram
        for i in range(20, 60):
            lab[i, i - 10:i + 10] = 3
        color_of = lambda r: (0, 255, 0)
        rgba = smooth_outline_rgba(lab, color_of, simplify_px=6.0, thickness=1)
        stairs = labels_to_outline(lab)
        assert rgba.shape == (80, 80, 4)
        assert rgba[..., 3].max() > 0
        # AA outline should occupy more than binary 1-px manhattan edges
        assert int((rgba[..., 3] > 20).sum()) != int((stairs > 0).sum())

