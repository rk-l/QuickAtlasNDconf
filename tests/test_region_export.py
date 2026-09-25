"""Tests for region image export (TIFF)."""

import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.region_export import masked_stack, save_extracted_region_images


def test_masked_stack_zeros_outside():
    vol = np.zeros((4, 8, 8), dtype=np.uint8)
    vol[:, 2:6, 2:6] = 200
    mask = np.zeros((4, 8, 8), dtype=np.uint8)
    mask[:, 3:5, 3:5] = 1
    out = masked_stack(vol, mask)
    assert out.shape == (4, 8, 8)
    assert out[0, 4, 4] == 200
    assert out[0, 0, 0] == 0
    assert out[0, 2, 2] == 0  # in volume blob but outside mask


def test_save_extracted_3d_multipage_and_per_region(tmp_path):
    vol = np.zeros((3, 16, 16), dtype=np.uint8)
    vol[:, 4:12, 4:12] = 180
    mask = np.zeros((3, 16, 16), dtype=np.uint8)
    mask[:, 4:12, 4:12] = 1
    ids = np.zeros((3, 16, 16), dtype=np.int32)
    ids[:, 4:12, 4:8] = 10
    ids[:, 4:12, 8:12] = 20
    written = save_extracted_region_images(
        tmp_path,
        "sample",
        input_3d=vol,
        mask_3d=mask,
        mask_ids_3d=ids,
        region_ids=[10, 20],
        region_acronym_of=lambda r: {10: "A", 20: "B"}[r],
    )
    assert any(p.endswith("combined.tif") for p in written)
    assert any("A_10.tif" in p for p in written)
    assert any("B_20.tif" in p for p in written)
    combined = tmp_path / "sample_extracted" / "combined.tif"
    assert combined.exists()
    arr = tifffile.imread(str(combined))
    assert arr.shape == (3, 16, 16)
    assert arr[1, 8, 8] == 180
    assert arr[1, 0, 0] == 0


def test_save_extracted_2d_fallback(tmp_path):
    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    rgb[2:8, 2:10] = (0, 100, 200)
    written = save_extracted_region_images(
        tmp_path, "sample2", cropped_rgb=rgb,
    )
    assert written
    path = tmp_path / "sample2_extracted" / "combined_cropped.tif"
    assert path.exists()
    arr = tifffile.imread(str(path))
    assert arr.shape[:2] == (10, 12)
