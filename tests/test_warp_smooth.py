"""Tests for NonlinearTransform: build_remap, remap_nearest, warp_annotation_smooth."""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transforms.nonlinear import NonlinearTransform


class TestBuildRemap:
    def test_identity_with_no_markers(self):
        mx, my = NonlinearTransform.build_remap({}, (64, 64))
        assert mx.shape == (64, 64)
        assert my.shape == (64, 64)
        np.testing.assert_allclose(mx[0, :10], np.arange(10, dtype=np.float32), atol=1e-4)
        np.testing.assert_allclose(my[:10, 0], np.arange(10, dtype=np.float32), atol=1e-4)

    def test_output_shape(self):
        mx, my = NonlinearTransform.build_remap({}, (64, 64), (32, 48))
        assert mx.shape == (32, 48)
        assert my.shape == (32, 48)

    def test_with_markers(self):
        markers = {
            0: {"source": (32.0, 32.0), "target": (34.0, 34.0)},
        }
        mx, my = NonlinearTransform.build_remap(markers, (64, 64))
        assert mx.shape == (64, 64)


class TestRemapNearest:
    def test_identity_remap(self):
        label = np.zeros((32, 32), dtype=np.int32)
        label[5:15, 5:15] = 42
        mx, my = NonlinearTransform.build_remap({}, (32, 32))
        out = NonlinearTransform.remap_nearest(label.astype(np.float32), mx, my)
        np.testing.assert_array_equal(out.astype(np.int32), label)


class TestWarpAnnotationSmooth:
    def _make_label(self, h=64, w=64):
        arr = np.zeros((h, w), dtype=np.int32)
        arr[:, :w // 2] = 10
        arr[:, w // 2:] = 20
        return arr

    def test_preserves_ids(self):
        label = self._make_label()
        mx, my = NonlinearTransform.build_remap({}, (64, 64))
        out = NonlinearTransform.warp_annotation_smooth(label, mx, my, [10, 20])
        unique = set(np.unique(out))
        assert unique <= {0, 10, 20}
        assert 10 in unique
        assert 20 in unique

    def test_output_shape(self):
        label = self._make_label()
        mx, my = NonlinearTransform.build_remap({}, (64, 64))
        out = NonlinearTransform.warp_annotation_smooth(label, mx, my, [10, 20])
        assert out.shape == (64, 64)

    def test_threshold_effect(self):
        label = self._make_label()
        mx, my = NonlinearTransform.build_remap({}, (64, 64))
        out_low = NonlinearTransform.warp_annotation_smooth(label, mx, my, [10, 20], threshold=0.1)
        out_high = NonlinearTransform.warp_annotation_smooth(label, mx, my, [10, 20], threshold=0.9)
        assert np.count_nonzero(out_low) >= np.count_nonzero(out_high)

    def test_empty_region_ids(self):
        label = self._make_label()
        mx, my = NonlinearTransform.build_remap({}, (64, 64))
        out = NonlinearTransform.warp_annotation_smooth(label, mx, my, [])
        assert np.all(out == 0)

    def test_identity_warp_matches_input(self):
        label = self._make_label()
        mx, my = NonlinearTransform.build_remap({}, (64, 64))
        out = NonlinearTransform.warp_annotation_smooth(label, mx, my, [10, 20])
        np.testing.assert_array_equal(out, label)
