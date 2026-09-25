"""Slice precomputed region meshes: plane ∩ surface → UV polygons → raster."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..models.project_state import AffineParams
from ..models.region_meshes import RegionMeshStore
from ..transforms.nonlinear import NonlinearTransform


def slice_basis(params: AffineParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (origin, u_vec, v_vec) in atlas (z,y,x) — wait atlas uses (z,y,x) but
    AffineParams pos/scale use (x,y,z) as in extract_slice.

    Matches ``AffineTransform._slice_coord_grid``:
      point_xyz = (pos_x, pos_y, pos_z) + gu * u + gv * v
    We store mesh vertices as (z, y, x), so convert.
    """
    rot = Rotation.from_euler(
        "xyz",
        [np.deg2rad(params.rot_x), np.deg2rad(params.rot_y), np.deg2rad(params.rot_z)],
    )
    R = rot.as_matrix()
    u_xyz = R[:, 0] * params.scale_x  # (x,y,z) components
    v_xyz = R[:, 1] * params.scale_y
    origin_xyz = np.array(
        [params.pos_x, params.pos_y, params.pos_z], dtype=np.float64
    )
    # Convert xyz → zyx for mesh coords
    origin = np.array([origin_xyz[2], origin_xyz[1], origin_xyz[0]], dtype=np.float64)
    u_vec = np.array([u_xyz[2], u_xyz[1], u_xyz[0]], dtype=np.float64)
    v_vec = np.array([v_xyz[2], v_xyz[1], v_xyz[0]], dtype=np.float64)
    return origin, u_vec, v_vec


def uv_to_pixel(
    gu: np.ndarray,
    gv: np.ndarray,
    out_h: int,
    out_w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map continuous grid coords (same as linspace in extract) → pixel col,row."""
    # linspace(-w/2, w/2, w):  gu(i) = -w/2 + i * w/(w-1)  for w>1
    if out_w <= 1:
        col = np.zeros_like(gu)
    else:
        col = (gu + out_w * 0.5) * (out_w - 1) / out_w
    if out_h <= 1:
        row = np.zeros_like(gv)
    else:
        row = (gv + out_h * 0.5) * (out_h - 1) / out_h
    return col, row


def project_zyx_to_uv(
    points_zyx: np.ndarray,
    origin: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares project atlas points onto slice UV (gu, gv)."""
    if points_zyx.size == 0:
        return np.zeros(0), np.zeros(0)
    A = np.column_stack([u_vec, v_vec])  # 3x2
    delta = points_zyx.astype(np.float64) - origin.reshape(1, 3)
    # (N,2) via lstsq for each — solve A @ [gu,gv]^T = delta^T
    uv, _, _, _ = np.linalg.lstsq(A, delta.T, rcond=None)
    return uv[0].astype(np.float64), uv[1].astype(np.float64)


def _plane_segments_zyx(
    verts: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Return (S, 2, 3) intersection segments in atlas zyx."""
    if faces.size == 0 or verts.size == 0:
        return np.zeros((0, 2, 3), dtype=np.float64)

    dist = (verts.astype(np.float64) - origin.reshape(1, 3)) @ normal
    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    d0, d1, d2 = dist[f0], dist[f1], dist[f2]

    # Discard faces entirely on one side (strict)
    same = ((d0 > eps) & (d1 > eps) & (d2 > eps)) | (
        (d0 < -eps) & (d1 < -eps) & (d2 < -eps)
    )
    keep = ~same
    if not np.any(keep):
        return np.zeros((0, 2, 3), dtype=np.float64)

    f0, f1, f2 = f0[keep], f1[keep], f2[keep]
    d0, d1, d2 = d0[keep], d1[keep], d2[keep]
    n_faces = int(f0.size)

    # Collect up to 2 intersection points per face via 3 edges
    pts = np.full((n_faces, 2, 3), np.nan, dtype=np.float64)
    counts = np.zeros(n_faces, dtype=np.int32)

    def _accumulate(ia, ib, da, db):
        nonlocal pts, counts
        va = verts[ia].astype(np.float64)
        vb = verts[ib].astype(np.float64)
        # vertex on plane
        on_a = np.abs(da) <= eps
        cross = (da * db) < 0.0
        t = np.zeros(n_faces, dtype=np.float64)
        denom = da - db
        valid_cross = cross & (np.abs(denom) > eps)
        t[valid_cross] = da[valid_cross] / denom[valid_cross]
        hit = on_a | valid_cross
        if not np.any(hit):
            return
        p = va.copy()
        p[valid_cross] = va[valid_cross] + t[valid_cross, None] * (
            vb[valid_cross] - va[valid_cross]
        )
        # only take first two hits per face
        idx = np.where(hit)[0]
        for i in idx:
            c = counts[i]
            if c >= 2:
                continue
            pts[i, c] = p[i]
            counts[i] = c + 1

    _accumulate(f0, f1, d0, d1)
    _accumulate(f1, f2, d1, d2)
    _accumulate(f2, f0, d2, d0)

    good = counts >= 2
    if not np.any(good):
        return np.zeros((0, 2, 3), dtype=np.float64)
    segs = pts[good]
    # drop zero-length
    lens = np.linalg.norm(segs[:, 0] - segs[:, 1], axis=1)
    segs = segs[lens > eps]
    return segs


def _segments_to_polygons_uv(
    segs_zyx: np.ndarray,
    origin: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    quant: float = 0.05,
) -> List[np.ndarray]:
    """Stitch 3D segments into UV closed (or open) polylines as (N,2) float32 xy=col,row-space gu,gv."""
    if segs_zyx.size == 0:
        return []
    pts = segs_zyx.reshape(-1, 3)
    gu, gv = project_zyx_to_uv(pts, origin, u_vec, v_vec)
    uv = np.column_stack([gu, gv])  # (2S, 2)
    a = uv[0::2]
    b = uv[1::2]

    def key(p: np.ndarray) -> Tuple[int, int]:
        return (int(round(p[0] / quant)), int(round(p[1] / quant)))

    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    pos: Dict[Tuple[int, int], np.ndarray] = {}
    for p, q in zip(a, b):
        ka, kb = key(p), key(q)
        if ka == kb:
            continue
        pos[ka] = p
        pos[kb] = q
        adj[ka].append(kb)
        adj[kb].append(ka)

    used_edges = set()
    polys: List[np.ndarray] = []

    def edge_id(x, y):
        return (x, y) if x <= y else (y, x)

    for start in list(adj.keys()):
        for nbr in adj[start]:
            e0 = edge_id(start, nbr)
            if e0 in used_edges:
                continue
            # walk a chain / loop
            chain_keys = [start]
            prev, cur = None, start
            while True:
                next_opts = [n for n in adj[cur] if n != prev]
                # prefer unused edges
                next_opts = [
                    n for n in next_opts if edge_id(cur, n) not in used_edges
                ]
                if not next_opts:
                    break
                nxt = next_opts[0]
                used_edges.add(edge_id(cur, nxt))
                chain_keys.append(nxt)
                prev, cur = cur, nxt
                if cur == start and len(chain_keys) > 2:
                    break
                if len(chain_keys) > 100000:
                    break
            if len(chain_keys) < 3:
                continue
            poly = np.array([pos[k] for k in chain_keys], dtype=np.float32)
            # close if endpoints meet
            if key(poly[0]) == key(poly[-1]) and poly.shape[0] > 3:
                poly = poly[:-1]
            if poly.shape[0] >= 3:
                polys.append(poly)
    return polys


def mesh_slice_polygons_uv(
    verts: np.ndarray,
    faces: np.ndarray,
    params: AffineParams,
    *,
    quant: float = 0.05,
) -> List[np.ndarray]:
    """Plane ∩ mesh → list of UV polygons as (N,2) in (gu, gv)."""
    origin, u_vec, v_vec = slice_basis(params)
    normal = np.cross(u_vec, v_vec)
    nlen = np.linalg.norm(normal)
    if nlen < 1e-12:
        return []
    normal = normal / nlen

    # AABB cull vs plane slab
    vmin = verts.min(axis=0).astype(np.float64)
    vmax = verts.max(axis=0).astype(np.float64)
    corners = np.array(
        [
            [vmin[0], vmin[1], vmin[2]],
            [vmin[0], vmin[1], vmax[2]],
            [vmin[0], vmax[1], vmin[2]],
            [vmin[0], vmax[1], vmax[2]],
            [vmax[0], vmin[1], vmin[2]],
            [vmax[0], vmin[1], vmax[2]],
            [vmax[0], vmax[1], vmin[2]],
            [vmax[0], vmax[1], vmax[2]],
        ],
        dtype=np.float64,
    )
    cd = (corners - origin) @ normal
    if float(cd.min()) > 1e-3 or float(cd.max()) < -1e-3:
        return []

    segs = _plane_segments_zyx(verts, faces, origin, normal)
    return _segments_to_polygons_uv(segs, origin, u_vec, v_vec, quant=quant)


def polygons_uv_to_pixels(
    polys_uv: List[np.ndarray],
    out_h: int,
    out_w: int,
) -> List[np.ndarray]:
    """(gu,gv) polygons → (col, row) pixel polygons matching extract_slice."""
    out: List[np.ndarray] = []
    for poly in polys_uv:
        col, row = uv_to_pixel(poly[:, 0], poly[:, 1], out_h, out_w)
        out.append(np.column_stack([col, row]).astype(np.float32))
    return out


def transform_polygons_to_output(
    polys_px: List[np.ndarray],
    *,
    extract_h: int,
    extract_w: int,
    base_params_dict: dict,
    comp_h: int,
    comp_w: int,
    has_composite: bool,
    markers: Optional[dict],
    match_input: bool,
    cr0: int,
    cr1: int,
    cc0: int,
    cc1: int,
    out_h: int,
    out_w: int,
) -> List[np.ndarray]:
    """Apply Y-flip, display_scale/offset, forward warp, optional input crop/scale."""
    ds = float(base_params_dict.get("display_scale", 1.0))
    ox = float(base_params_dict.get("offset_x", 0))
    oy = float(base_params_dict.get("offset_y", 0))

    if has_composite:
        scaled_h = max(1, int(comp_h * ds))
        scaled_w = max(1, int(comp_w * ds))
    else:
        scaled_h = max(1, int(extract_h * ds))
        scaled_w = max(1, int(extract_w * ds))

    sx = scaled_w / max(1, extract_w)
    sy = scaled_h / max(1, extract_h)

    transformed: List[np.ndarray] = []
    for poly in polys_px:
        # Y flip like ann_slice_raw[::-1, :]
        col = poly[:, 0]
        row = (extract_h - 1) - poly[:, 1]
        col = col * sx + (ox if has_composite else 0.0)
        row = row * sy + (oy if has_composite else 0.0)
        pts = np.column_stack([col, row]).astype(np.float32)
        transformed.append(pts)

    if markers:
        flat = [p for p in transformed if p.shape[0] > 0]
        if flat:
            all_pts = np.concatenate(flat, axis=0)
            warped = NonlinearTransform.warp_points_forward(
                markers, all_pts, image_shape=(comp_h, comp_w) if has_composite
                else (scaled_h, scaled_w),
            )
            # split back
            out_list: List[np.ndarray] = []
            i0 = 0
            for p in transformed:
                n = p.shape[0]
                out_list.append(warped[i0 : i0 + n].astype(np.float32))
                i0 += n
            transformed = out_list

    if match_input:
        crop_h = max(1, cr1 - cr0)
        crop_w = max(1, cc1 - cc0)
        sx2 = out_w / crop_w
        sy2 = out_h / crop_h
        scaled: List[np.ndarray] = []
        for pts in transformed:
            col = (pts[:, 0] - cc0) * sx2
            row = (pts[:, 1] - cr0) * sy2
            scaled.append(np.column_stack([col, row]).astype(np.float32))
        transformed = scaled

    return transformed


def _chaikin_closed_xy(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(p) < 3:
        return p
    for _ in range(max(0, int(iterations))):
        nxt = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * nxt
        r = 0.25 * p + 0.75 * nxt
        stacked = np.empty((len(p) * 2, 2), dtype=np.float32)
        stacked[0::2] = q
        stacked[1::2] = r
        p = stacked
    return p


def smooth_polygons_px(
    polys: List[np.ndarray],
    simplify_px: float,
) -> List[np.ndarray]:
    """Smooth closed polygons in *output pixel* coordinates (extraction grid)."""
    if not simplify_px or simplify_px <= 0:
        return polys
    e = float(simplify_px)
    out: List[np.ndarray] = []
    for poly in polys:
        if poly is None or poly.shape[0] < 3:
            continue
        pts = poly.astype(np.float32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(pts, e, True)
        if approx is None or len(approx) < 3:
            continue
        smooth = _chaikin_closed_xy(approx.reshape(-1, 2), iterations=2)
        out.append(smooth.astype(np.float32))
    return out


def rasterize_label_polygons(
    polys_by_id: Dict[int, List[np.ndarray]],
    out_h: int,
    out_w: int,
) -> np.ndarray:
    """Fill polygons into an int32 label map (later IDs overwrite)."""
    canvas = np.zeros((out_h, out_w), dtype=np.int32)
    shift = 4
    scale = 1 << shift
    for rid in sorted(polys_by_id.keys()):
        for poly in polys_by_id[rid]:
            if poly is None or poly.shape[0] < 3:
                continue
            pts = np.round(np.asarray(poly, dtype=np.float64) * scale).astype(np.int32)
            pts = pts.reshape(-1, 1, 2)
            cv2.fillPoly(canvas, [pts], int(rid), lineType=cv2.LINE_8, shift=shift)
    return canvas


def render_regions_from_meshes(
    store: RegionMeshStore,
    params: AffineParams,
    region_ids: Sequence[int],
    *,
    extract_shape: Tuple[int, int],
    base_params_dict: dict,
    comp_h: int,
    comp_w: int,
    cr0: int,
    cr1: int,
    cc0: int,
    cc1: int,
    out_h: int,
    out_w: int,
    has_composite: bool,
    match_input: bool,
    markers: Optional[dict] = None,
    simplify_px: float = -1.0,
) -> np.ndarray:
    """Full mesh path for one Z (params.pos_z already set)."""
    extract_h, extract_w = extract_shape
    polys_by_id: Dict[int, List[np.ndarray]] = {}
    for rid in region_ids:
        mesh = store.mesh(int(rid))
        if mesh is None:
            continue
        verts, faces = mesh
        polys_uv = mesh_slice_polygons_uv(verts, faces, params)
        if not polys_uv:
            continue
        # Keep UV polygons raw. Smoothing in atlas-UV with Tab-3/4
        # simplify_px (e.g. 8) is ~8 atlas voxels and leaves huge cracks.
        polys_px = polygons_uv_to_pixels(polys_uv, extract_h, extract_w)
        polys_out = transform_polygons_to_output(
            polys_px,
            extract_h=extract_h,
            extract_w=extract_w,
            base_params_dict=base_params_dict,
            comp_h=comp_h,
            comp_w=comp_w,
            has_composite=has_composite,
            markers=markers,
            match_input=match_input,
            cr0=cr0,
            cr1=cr1,
            cc0=cc0,
            cc1=cc1,
            out_h=out_h,
            out_w=out_w,
        )
        if simplify_px and simplify_px > 0:
            polys_out = smooth_polygons_px(polys_out, float(simplify_px))
        if polys_out:
            polys_by_id[int(rid)] = polys_out

    labels = rasterize_label_polygons(polys_by_id, out_h, out_w)
    if np.any(labels):
        from .smooth_resize import _fill_gaps_nearest
        labels = _fill_gaps_nearest(labels, labels != 0)
    return labels
