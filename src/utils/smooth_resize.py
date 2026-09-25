"""
Smooth resizing and Z-interpolation for atlas region masks.
Used when building 3D volume with "Smooth contours" (3-slice + Z linear interpolation).
"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from typing import List, Optional, Sequence, Tuple, Union

_PARALLEL_MIN_REGIONS = 4


def _parallel_workers(n_regions: int, cap: int = 8) -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(n_regions, cap, cpu))


def _gaussian_kernel_size(sigma: float) -> int:
    """Odd kernel size covering ~±2σ."""
    if sigma <= 0:
        return 0
    k = int(round(sigma * 4)) | 1
    return max(3, k)


def _soften_float_mask(mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return mask
    k = _gaussian_kernel_size(sigma)
    return cv2.GaussianBlur(mask, (k, k), sigmaX=sigma, sigmaY=sigma)


def _argmax_labels(
    acc: np.ndarray,
    region_ids: Sequence[int],
    threshold: float,
) -> np.ndarray:
    """(H,W,N) float stacks → (H,W) int32 labels via argmax + threshold."""
    out_h, out_w, _ = acc.shape
    out = np.zeros((out_h, out_w), dtype=np.int32)
    idx = np.argmax(acc, axis=-1)
    max_val = np.max(acc, axis=-1)
    for i, rid in enumerate(region_ids):
        out[(idx == i) & (max_val >= threshold)] = int(rid)
    return out


def soften_label_boundaries(
    label_map: np.ndarray,
    region_ids: Optional[Sequence[int]] = None,
    sigma: float = 1.0,
    threshold: float = 0.5,
    parallel: bool = True,
) -> np.ndarray:
    """
    Soften jagged label boundaries via per-ID Gaussian blur + argmax.

    Slower than :func:`vector_smooth_labels` (full-image blur per region).
    Prefer vector smooth for interactive Tab 3 / Tab 4.
    """
    lab = np.asarray(label_map, dtype=np.int32)
    if region_ids is None:
        ids = [int(x) for x in np.unique(lab) if int(x) != 0]
    else:
        ids = [int(x) for x in region_ids]
    if not ids or sigma <= 0:
        return lab.copy()

    h, w = lab.shape[:2]
    n_ids = len(ids)
    acc = np.zeros((h, w, n_ids), dtype=np.float32)

    def _one(i_rid):
        i, rid = i_rid
        mask = (lab == rid).astype(np.float32)
        return i, _soften_float_mask(mask, sigma)

    if parallel and n_ids >= _PARALLEL_MIN_REGIONS:
        workers = _parallel_workers(n_ids)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, soft in pool.map(_one, enumerate(ids)):
                acc[:, :, i] = soft
    else:
        for i, rid in enumerate(ids):
            acc[:, :, i] = _soften_float_mask((lab == rid).astype(np.float32), sigma)

    return _argmax_labels(acc, ids, threshold)


def _fill_region_from_contours(
    mask: np.ndarray,
    *,
    out_h: int,
    out_w: int,
    scale_x: float,
    scale_y: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    simplify_px: float = 1.5,
) -> np.ndarray:
    """Contour *mask* → optional scale/offset → fill at ``(out_h, out_w)``.

    ``simplify_px`` is epsilon in *output* pixels (after scale).
    """
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE,
    )
    canvas = np.zeros((out_h, out_w), dtype=np.uint8)
    if not contours:
        return canvas
    hier = hierarchy[0] if hierarchy is not None else None
    # Simplify in *source* pixels first. After upscale, a 1-voxel stair is
    # many display pixels; epsilon-after-scale (1–2 px) cannot flatten it.
    sc = max(float(scale_x), float(scale_y), 1e-6)
    if sc > 1.01:
        e_src = max(float(simplify_px) / sc, 1.35)
    else:
        e_src = max(float(simplify_px), 0.0)
    for i, cnt in enumerate(contours):
        if len(cnt) < 3:
            continue
        pts = cnt.astype(np.float32)
        if e_src > 0:
            approx = cv2.approxPolyDP(pts, e_src, True)
        else:
            approx = pts
        if len(approx) < 3:
            continue
        # Do not Chaikin here — corner-cutting shrinks polygons and opens
        # gaps between neighboring regions. Smoothness comes from approxPolyDP.
        approx = approx.reshape(-1, 2)
        approx[:, 0] = approx[:, 0] * scale_x + offset_x
        approx[:, 1] = approx[:, 1] * scale_y + offset_y
        approx_i = np.round(approx).astype(np.int32).reshape(-1, 1, 2)
        is_hole = hier is not None and hier[i][3] >= 0
        cv2.fillPoly(canvas, [approx_i], 0 if is_hole else 1)
    return canvas


def _chaikin_closed(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Corner-cutting; ``pts`` is (N, 2) float, treated as a closed loop."""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(p) < 3:
        return p
    n_iter = max(0, int(iterations))
    for _ in range(n_iter):
        nxt = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * nxt
        r = 0.25 * p + 0.75 * nxt
        stacked = np.empty((len(p) * 2, 2), dtype=np.float32)
        stacked[0::2] = q
        stacked[1::2] = r
        p = stacked
    return p


def _fill_gaps_nearest(out: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """Assign holes *inside keep_mask* to the nearest already-labeled pixel.

    Does not expand into background. Removes cracks from independent
    per-region polygon fills without putting voxel stairs back.
    """
    from scipy.ndimage import distance_transform_edt

    out = np.asarray(out, dtype=np.int32)
    keep = np.asarray(keep_mask, dtype=bool)
    hole = keep & (out == 0)
    if not np.any(hole):
        return out
    if not np.any(out != 0):
        return out
    _, inds = distance_transform_edt(out == 0, return_indices=True)
    iy, ix = inds[0], inds[1]
    filled = out.copy()
    filled[hole] = out[iy[hole], ix[hole]]
    return filled


def labels_to_outline(
    label_map: np.ndarray,
    region_ids: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """QuickNII-style outline: keep only label pixels that touch a different ID.

    Filled regions become 1-px (manhattan) boundary strokes — the clean contour
    look QuickNII shows when Outline is checked.
    """
    lab = np.asarray(label_map, dtype=np.int32)
    if region_ids is not None:
        keep = np.isin(lab, list(region_ids))
        work = np.where(keep, lab, 0)
    else:
        work = lab
    if not np.any(work):
        return np.zeros_like(lab)

    # Boundary = pixel whose N/S/E/W neighbor differs (or is out of bounds / 0)
    h, w = work.shape
    edge = np.zeros_like(work, dtype=bool)
    edge[:, 1:] |= work[:, 1:] != work[:, :-1]
    edge[:, :-1] |= work[:, :-1] != work[:, 1:]
    edge[1:, :] |= work[1:, :] != work[:-1, :]
    edge[:-1, :] |= work[:-1, :] != work[1:, :]
    out = np.zeros_like(lab)
    out[edge & (work != 0)] = work[edge & (work != 0)]
    return out


def smooth_outline_rgba(
    label_map: np.ndarray,
    color_of,
    region_ids: Optional[Sequence[int]] = None,
    simplify_px: float = 8.0,
    thickness: int = 1,
) -> np.ndarray:
    """Optional display-only anti-aliased borders. Extraction uses filled labels."""
    lab = np.asarray(label_map, dtype=np.int32)
    if region_ids is None:
        ids = [int(x) for x in np.unique(lab) if int(x) != 0]
    else:
        ids = [int(x) for x in region_ids]
    h, w = lab.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    e = max(float(simplify_px), 1.35)
    th = max(1, int(thickness))
    for rid in ids:
        mask = (lab == rid).astype(np.uint8)
        if int(mask.sum()) < 8:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        color = tuple(int(c) for c in color_of(int(rid)))
        for cnt in contours:
            if len(cnt) < 3:
                continue
            approx = cv2.approxPolyDP(cnt.astype(np.float32), e, True)
            if len(approx) < 2:
                continue
            smooth = _chaikin_closed(approx.reshape(-1, 2), iterations=2)
            pts = np.round(smooth).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(rgb, [pts], True, color, th, lineType=cv2.LINE_AA)
            cv2.polylines(alpha, [pts], True, 255, th, lineType=cv2.LINE_AA)
    return np.dstack([rgb, alpha])


def colorize_labels_rgb(label_map: np.ndarray, color_of) -> np.ndarray:
    """Integer label map → RGB uint8 using ``color_of(rid) -> (R,G,B)``."""
    lab = np.asarray(label_map, dtype=np.int32)
    rgb = np.zeros((*lab.shape, 3), dtype=np.uint8)
    for rid in np.unique(lab):
        if rid == 0:
            continue
        rgb[lab == rid] = np.asarray(color_of(int(rid)), dtype=np.uint8)
    return rgb


def _union_alpha_smooth(
    lab: np.ndarray,
    out_hw: Tuple[int, int],
    simplify_px: float,
    aa_sigma: float = 1.4,
) -> np.ndarray:
    """Smooth alpha for brain-vs-background (outer silhouette only).

    Internal partitions are not in this mask. Voxel stairs on the outer
    contour are simplified then filled at display resolution.
    """
    oh, ow = int(out_hw[0]), int(out_hw[1])
    union = (lab != 0).astype(np.uint8)
    if not np.any(union):
        return np.zeros((oh, ow), dtype=np.float32)
    nh, nw = union.shape
    filled = _fill_region_from_contours(
        union,
        out_h=oh,
        out_w=ow,
        scale_x=ow / max(1, nw),
        scale_y=oh / max(1, nh),
        simplify_px=float(simplify_px),
    ).astype(np.float32)
    if aa_sigma > 0:
        filled = cv2.GaussianBlur(filled, (0, 0), aa_sigma)
        mx = float(filled.max())
        if mx > 0:
            filled = filled / mx
    else:
        filled = np.clip(filled, 0, 1)
    # Never punch holes inside the original brain: keep at least LINEAR union
    src = union.astype(np.float32)
    if (nh, nw) != (oh, ow):
        src = cv2.resize(src, (ow, oh), interpolation=cv2.INTER_LINEAR)
    return np.maximum(filled, src)


def quicknii_bilinear_overlay(
    label_map: np.ndarray,
    out_hw: Tuple[int, int],
    color_of,
    native_hw: Optional[Tuple[int, int]] = None,
    outer_simplify_px: float = 4.0,
) -> np.ndarray:
    """QuickNII on-screen look: bilinear RGB + smooth outer alpha (RGBA).

    Internal region colors: colorize at atlas pixels, ``INTER_LINEAR``.
    Outer brain/background edge: simplified union contour (voxel stairs
    would otherwise survive as a hard silhouette even with bilinear RGB).
    """
    lab = np.asarray(label_map, dtype=np.int32)
    if native_hw is not None:
        ny, nx = int(native_hw[0]), int(native_hw[1])
        if lab.shape[0] != ny or lab.shape[1] != nx:
            lab = cv2.resize(lab, (nx, ny), interpolation=cv2.INTER_NEAREST)
    rgb_n = colorize_labels_rgb(lab, color_of)
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if rgb_n.shape[0] == oh and rgb_n.shape[1] == ow:
        rgb = rgb_n
    else:
        rgb = cv2.resize(rgb_n, (ow, oh), interpolation=cv2.INTER_LINEAR)
    if outer_simplify_px < 0:
        return rgb
    alpha = _union_alpha_smooth(lab, (oh, ow), simplify_px=outer_simplify_px)
    a8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([rgb, a8])


def vector_smooth_labels(
    label_map: np.ndarray,
    region_ids: Optional[Sequence[int]] = None,
    simplify_px: float = 1.5,
    min_area: int = 4,
) -> np.ndarray:
    """
    Fast region-boundary smooth by on-the-fly vectorization.

    For each region: ``findContours`` → ``approxPolyDP`` → ``fillPoly``.
    Only partition outlines are simplified — overall atlas placement is unchanged.

    Parameters
    ----------
    simplify_px : float
        Polygon simplification epsilon in pixels (approxPolyDP).
        Larger = smoother / fewer vertices. Typical 1.0–2.5.
    """
    lab = np.asarray(label_map, dtype=np.int32)
    if region_ids is None:
        ids = [int(x) for x in np.unique(lab) if int(x) != 0]
    else:
        ids = [int(x) for x in region_ids]
    if not ids or simplify_px < 0:
        return lab.copy()

    h, w = lab.shape[:2]
    out = lab.copy()
    id_set = set(ids)
    for rid in ids:
        out[lab == rid] = 0

    ranked = sorted(
        ((int(np.count_nonzero(lab == rid)), rid) for rid in ids),
        reverse=True,
    )
    for area, rid in ranked:
        if area < min_area:
            continue
        mask = (lab == rid).astype(np.uint8)
        filled = _fill_region_from_contours(
            mask, out_h=h, out_w=w, scale_x=1.0, scale_y=1.0,
            simplify_px=float(simplify_px),
        )
        out[filled > 0] = rid

    keep = np.isin(lab, list(id_set))
    out = _fill_gaps_nearest(out, keep)
    return out


def vector_resize_labels(
    label_map: np.ndarray,
    out_shape: Tuple[int, int],
    region_ids: Optional[Sequence[int]] = None,
    simplify_px: float = 1.5,
    min_area: int = 2,
) -> np.ndarray:
    """
    Upsample (or downsample) a label map so boundaries look smooth at *out_shape*.

    Unlike ``cv2.INTER_NEAREST`` resize (which enlarges voxel stairs), this
    traces the **union** contour at source resolution, scales vertices, fills at
    the destination grid, then paints region IDs from a NEAREST upsample inside
    that smooth silhouette. Outer edge is smooth; internal layer borders stay
    faithful to the atlas partition.
    """
    lab = np.asarray(label_map, dtype=np.int32)
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    src_h, src_w = lab.shape[:2]
    if out_h == src_h and out_w == src_w:
        return vector_smooth_labels(lab, region_ids, simplify_px, min_area)

    if region_ids is None:
        ids = [int(x) for x in np.unique(lab) if int(x) != 0]
    else:
        ids = [int(x) for x in region_ids]

    if not ids or simplify_px < 0:
        return cv2.resize(lab, (out_w, out_h), interpolation=cv2.INTER_NEAREST)

    sx = out_w / max(1, src_w)
    sy = out_h / max(1, src_h)

    # Background (non-selected): NEAREST
    bg = lab.copy()
    for rid in ids:
        bg[lab == rid] = 0
    out = cv2.resize(bg, (out_w, out_h), interpolation=cv2.INTER_NEAREST)

    sel = np.where(np.isin(lab, ids), lab, 0).astype(np.int32)
    union = (sel != 0).astype(np.uint8)
    if int(union.sum()) < min_area:
        return out.astype(np.int32)

    smooth_u = _fill_region_from_contours(
        union,
        out_h=out_h,
        out_w=out_w,
        scale_x=sx,
        scale_y=sy,
        simplify_px=float(simplify_px),
    )
    near = cv2.resize(sel, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    # Inside smooth silhouette: keep NEAREST IDs; outside selected → 0
    painted = np.where(smooth_u > 0, near, 0).astype(np.int32)
    # If NEAREST missed a silhouette pixel, pick nearest nonzero label via dilate
    miss = (smooth_u > 0) & (painted == 0)
    if np.any(miss):
        # one-pixel dilate of near labels into holes
        for rid in ids:
            m = (near == rid).astype(np.uint8)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            painted[(miss) & (m > 0) & (painted == 0)] = rid
    out[painted != 0] = painted[painted != 0]
    out = _fill_gaps_nearest(out, (smooth_u > 0) | (out != 0))
    return out.astype(np.int32)


def resize_annotation_smooth(
    ann_crop: np.ndarray,
    out_shape: Tuple[int, int],
    region_ids: List[int],
    threshold: float = 0.5,
    parallel: bool = True,
    soften_sigma: float = 0.0,
) -> np.ndarray:
    """
    Resize a label map to out_shape with smooth boundaries (per-ID float mask,
    LINEAR resize, optional Gaussian soften, then argmax + threshold).

    Parameters
    ----------
    ann_crop : (H, W) int32
        Label map (0 or region IDs).
    out_shape : (out_h, out_w)
        Target size.
    region_ids : list of int
        Region IDs to consider (e.g. selected_region_ids).
    threshold : float
        Pixels with max mask value below this become 0.
    parallel : bool
        When True and len(region_ids) >= 4, resize masks in parallel.
    soften_sigma : float
        Gaussian σ (px) applied to each float mask after LINEAR resize.
        0 = off (old behavior). Typical 0.8–1.5 for stair-step reduction.

    Returns
    -------
    (out_h, out_w) int32 label map.
    """
    out_h, out_w = out_shape
    out = np.zeros((out_h, out_w), dtype=np.int32)
    if len(region_ids) == 0:
        return out

    n_ids = len(region_ids)
    acc = np.zeros((out_h, out_w, n_ids), dtype=np.float32)

    def _resize_one(i_rid):
        i, rid = i_rid
        mask = (ann_crop == rid).astype(np.float32)
        resized = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return i, _soften_float_mask(resized, soften_sigma)

    if parallel and n_ids >= _PARALLEL_MIN_REGIONS:
        workers = _parallel_workers(n_ids)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, resized in pool.map(_resize_one, enumerate(region_ids)):
                acc[:, :, i] = resized
    else:
        for i, rid in enumerate(region_ids):
            mask = (ann_crop == rid).astype(np.float32)
            resized = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            acc[:, :, i] = _soften_float_mask(resized, soften_sigma)

    return _argmax_labels(acc, region_ids, threshold)


def interpolate_z_linear(
    slices_3: Union[Tuple[np.ndarray, np.ndarray, np.ndarray], List[np.ndarray]],
    n_slices: int,
    region_ids: List[int],
    invert: bool = False,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Generate n_slices label maps by linear interpolation in Z between 3 slices.
    slices_3 = (L_top, L_mid, L_bot), each (H, W) int32.
    Output slice 0 = top (or bottom if invert), output slice n_slices-1 = bottom (or top if invert).
    """
    L0, L1, L2 = slices_3
    out_h, out_w = L0.shape[:2]
    volume = np.zeros((n_slices, out_h, out_w), dtype=np.int32)
    if len(region_ids) == 0:
        return volume

    for t in range(n_slices):
        pos = t / max(1, n_slices - 1)
        if invert:
            pos = 1.0 - pos
        if pos <= 0.5:
            w0 = 1.0 - 2.0 * pos
            w1 = 2.0 * pos
            w2 = 0.0
        else:
            w0 = 0.0
            w1 = 2.0 * (1.0 - pos)
            w2 = 2.0 * pos - 1.0
        w0 = max(0.0, min(1.0, w0))
        w1 = max(0.0, min(1.0, w1))
        w2 = max(0.0, min(1.0, w2))

        acc = np.zeros((out_h, out_w, len(region_ids)), dtype=np.float32)
        for i, rid in enumerate(region_ids):
            m0 = (L0 == rid).astype(np.float32)
            m1 = (L1 == rid).astype(np.float32)
            m2 = (L2 == rid).astype(np.float32)
            acc[:, :, i] = w0 * m0 + w1 * m1 + w2 * m2

        idx = np.argmax(acc, axis=-1)
        max_val = np.max(acc, axis=-1)
        for i, rid in enumerate(region_ids):
            volume[t][(idx == i) & (max_val >= threshold)] = rid

    return volume
