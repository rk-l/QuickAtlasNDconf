"""Tests for precomputed CCF region mesh store + plane slice rasterization."""

from __future__ import annotations

import numpy as np
import pytest
from skimage.measure import marching_cubes

from src.models.project_state import AffineParams
from src.models.region_meshes import RegionMeshStore, build_store_from_meshes
from src.transforms.nonlinear import NonlinearTransform
from src.utils.mesh_slice import (
    mesh_slice_polygons_uv,
    polygons_uv_to_pixels,
    rasterize_label_polygons,
    render_regions_from_meshes,
    transform_polygons_to_output,
)


def _sphere_mesh(size: int = 48, radius: float = 14.0, center=None):
    if center is None:
        center = (size / 2, size / 2, size / 2)
    zz, yy, xx = np.mgrid[:size, :size, :size]
    mask = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= radius**2
    verts, faces, _, _ = marching_cubes(mask.astype(np.float32), level=0.5)
    return verts.astype(np.float32), faces.astype(np.int32), mask.shape


def test_store_roundtrip(tmp_path):
    verts, faces, shape = _sphere_mesh()
    store = build_store_from_meshes(
        {42: (verts, faces)},
        resolution_um=25.0,
        volume_shape=shape,
    )
    path = tmp_path / "meshes.npz"
    store.save(path)
    loaded = RegionMeshStore.load(path)
    assert len(loaded) == 1
    assert loaded.has_region(42)
    v, f = loaded.mesh(42)
    assert v.shape == verts.shape
    assert f.shape == faces.shape
    np.testing.assert_allclose(v, verts, atol=1e-5)


def test_sphere_midplane_fills_disk():
    verts, faces, shape = _sphere_mesh(size=48, radius=14.0)
    store = build_store_from_meshes(
        {7: (verts, faces)},
        resolution_um=25.0,
        volume_shape=shape,
    )
    params = AffineParams(
        pos_x=24.0, pos_y=24.0, pos_z=24.0,
        rot_x=0.0, rot_y=0.0, rot_z=0.0,
        scale_x=1.0, scale_y=1.0,
        offset_x=0.0, offset_y=0.0,
        display_scale=1.0,
    )
    out = render_regions_from_meshes(
        store,
        params,
        [7],
        extract_shape=(48, 48),
        base_params_dict=params.to_dict(),
        comp_h=48,
        comp_w=48,
        cr0=0,
        cr1=48,
        cc0=0,
        cc1=48,
        out_h=48,
        out_w=48,
        has_composite=True,
        match_input=False,
        markers=None,
        simplify_px=-1.0,
    )
    n = int((out == 7).sum())
    # Disk area ~ π r^2 ≈ 616; allow wide tolerance for mesh/section artifacts
    assert n > 200, f"expected filled disk, got {n} pixels"
    # Roughly circular: centroid near center
    ys, xs = np.where(out == 7)
    assert abs(ys.mean() - 23.5) < 4.0
    assert abs(xs.mean() - 23.5) < 4.0


def test_polygons_exist_for_sphere():
    verts, faces, _ = _sphere_mesh()
    params = AffineParams(pos_x=24, pos_y=24, pos_z=24, scale_x=1, scale_y=1)
    polys = mesh_slice_polygons_uv(verts, faces, params)
    assert len(polys) >= 1
    assert max(p.shape[0] for p in polys) >= 8


def test_warp_points_forward_identity_corners():
    markers = {
        0: {"source": (10.0, 10.0), "target": (10.0, 10.0)},
        1: {"source": (50.0, 10.0), "target": (50.0, 10.0)},
        2: {"source": (10.0, 50.0), "target": (10.0, 50.0)},
        3: {"source": (50.0, 50.0), "target": (50.0, 50.0)},
    }
    pts = np.array([[30.0, 30.0], [20.0, 40.0]], dtype=np.float32)
    out = NonlinearTransform.warp_points_forward(markers, pts, (64, 64))
    np.testing.assert_allclose(out, pts, atol=1e-3)


def test_transform_yflip_and_offset():
    polys = [np.array([[10.0, 5.0], [20.0, 5.0], [15.0, 15.0]], dtype=np.float32)]
    params = {"display_scale": 2.0, "offset_x": 3.0, "offset_y": 4.0}
    extract_h, extract_w = 20, 30
    comp_h, comp_w = 100, 100
    out = transform_polygons_to_output(
        polys,
        extract_h=extract_h,
        extract_w=extract_w,
        base_params_dict=params,
        comp_h=comp_h,
        comp_w=comp_w,
        has_composite=True,
        markers=None,
        match_input=False,
        cr0=0, cr1=100, cc0=0, cc1=100,
        out_h=100, out_w=100,
    )
    # Matches volume_build: scaled = (comp * display_scale), then paste at offset
    scaled_w = int(comp_w * 2.0)
    scaled_h = int(comp_h * 2.0)
    sx = scaled_w / extract_w
    sy = scaled_h / extract_h
    row_flip = (extract_h - 1) - 5.0
    expect = [10.0 * sx + 3.0, row_flip * sy + 4.0]
    assert out[0].shape == (3, 2)
    np.testing.assert_allclose(out[0][0], expect, atol=1e-4)


def test_smooth_polygons_px_keeps_closed_triangle():
    from src.utils.mesh_slice import smooth_polygons_px
    tri = [np.array([[0.0, 0.0], [40.0, 0.0], [20.0, 30.0]], dtype=np.float32)]
    out = smooth_polygons_px(tri, simplify_px=2.0)
    assert len(out) == 1
    assert out[0].shape[0] >= 3

