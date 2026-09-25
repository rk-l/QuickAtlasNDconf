"""
Post-extract processing for Tab 4 volume build.
Separates atlas sampling (batch affine) from resize / warp / crop.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from ..transforms.nonlinear import NonlinearTransform
from .smooth_resize import vector_resize_labels, vector_smooth_labels


def process_extracted_slice(
    ann_slice_raw: np.ndarray,
    *,
    base_params_dict: dict,
    comp_h: int,
    comp_w: int,
    cr0: int,
    cr1: int,
    cc0: int,
    cc1: int,
    out_h: int,
    out_w: int,
    use_smooth: bool,
    sel_ids: Sequence[int],
    has_composite: bool,
    match_input: bool,
    warp_map_x: Optional[np.ndarray],
    warp_map_y: Optional[np.ndarray],
    threshold: float = 0.5,
    simplify_px: float = 1.5,
) -> np.ndarray:
    """Transform one raw atlas slice into composite/input space.

    When ``use_smooth``, selected regions are upsampled by contour→scale→fill
    (smooth at the enlarged grid) instead of NEAREST (which enlarges voxel stairs).
    Nonlinear remap is still NEAREST; a light vector smooth cleans 1-px stairs after.
    """
    del threshold  # kept for call-site compatibility; vector path does not use it
    ann_slice = np.asarray(ann_slice_raw)[::-1, :].astype(np.int32)

    ds = base_params_dict.get("display_scale", 1.0)
    if has_composite:
        scaled_h = max(1, int(comp_h * ds))
        scaled_w = max(1, int(comp_w * ds))
    else:
        scaled_h = max(1, int(ann_slice.shape[0] * ds))
        scaled_w = max(1, int(ann_slice.shape[1] * ds))

    sel_list = list(sel_ids)
    simp = float(simplify_px)

    # QuickNII-style: if already extracted at display resolution, do not NEAREST-upscale
    already_hires = (
        ann_slice.shape[0] == scaled_h and ann_slice.shape[1] == scaled_w
    )

    if already_hires:
        if use_smooth and sel_list and simp >= 0:
            ann_scaled = np.where(
                np.isin(ann_slice, sel_list), ann_slice.astype(np.int32), 0
            )
            # Light contour clean at native hi-res (no further upscale)
            ann_scaled = vector_smooth_labels(
                ann_scaled, region_ids=sel_list, simplify_px=simp,
            )
        else:
            ann_scaled = ann_slice
    elif use_smooth and sel_list and simp >= 0:
        # Contour at atlas extract res → fill at enlarged res (no stair stretch)
        ann_for_resize = np.where(
            np.isin(ann_slice, sel_list), ann_slice.astype(np.int32), 0
        )
        ann_scaled = vector_resize_labels(
            ann_for_resize, (scaled_h, scaled_w),
            region_ids=sel_list, simplify_px=simp,
        )
    else:
        ann_for_resize = ann_slice
        ann_scaled = cv2.resize(
            ann_for_resize.astype(np.int32), (scaled_w, scaled_h),
            interpolation=cv2.INTER_NEAREST,
        )

    if has_composite:
        ox = int(round(base_params_dict.get("offset_x", 0)))
        oy = int(round(base_params_dict.get("offset_y", 0)))
        ann_canvas = np.zeros((comp_h, comp_w), dtype=np.int32)
        r0 = max(0, oy)
        c0 = max(0, ox)
        r1 = min(comp_h, oy + scaled_h)
        c1 = min(comp_w, ox + scaled_w)
        sr0 = max(0, -oy)
        sc0 = max(0, -ox)
        rh = r1 - r0
        rw = c1 - c0
        if rh > 0 and rw > 0:
            ann_canvas[r0:r1, c0:c1] = ann_scaled[sr0:sr0 + rh, sc0:sc0 + rw]
        ann_slice = ann_canvas
    else:
        ann_slice = ann_scaled

    if warp_map_x is not None:
        ann_slice = NonlinearTransform.remap_nearest(
            ann_slice, warp_map_x, warp_map_y,
        )

    if match_input:
        region_crop = ann_slice[cr0:cr1, cc0:cc1]
        if use_smooth and sel_list and simp >= 0:
            ann_slice = vector_resize_labels(
                region_crop.astype(np.int32), (out_h, out_w),
                region_ids=sel_list, simplify_px=simp,
            )
        else:
            ann_slice = cv2.resize(
                region_crop.astype(np.int32), (out_w, out_h),
                interpolation=cv2.INTER_NEAREST,
            )
    elif use_smooth and sel_list and simp >= 0 and warp_map_x is not None:
        # Remap reintroduces 1-px stairs — clean at composite resolution
        ann_slice = vector_smooth_labels(
            ann_slice, region_ids=sel_list, simplify_px=simp,
        )

    return ann_slice


def process_extracted_slice_arg(arg: Tuple) -> Tuple[int, np.ndarray]:
    """Worker wrapper: (index, ann_slice_raw, kwargs...) -> (index, slice)."""
    i, ann_slice_raw, kw = arg
    return i, process_extracted_slice(ann_slice_raw, **kw)
