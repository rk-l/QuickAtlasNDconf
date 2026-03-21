"""
Smooth resizing and Z-interpolation for atlas region masks.
Used when building 3D volume with "Smooth contours" (3-slice + Z linear interpolation).
"""
import numpy as np
import cv2
from typing import List, Tuple, Union


def resize_annotation_smooth(
    ann_crop: np.ndarray,
    out_shape: Tuple[int, int],
    region_ids: List[int],
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Resize a label map to out_shape with smooth boundaries (per-ID float mask,
    LINEAR resize, then argmax + threshold). Preserves only region_ids; others become 0.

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

    Returns
    -------
    (out_h, out_w) int32 label map.
    """
    out_h, out_w = out_shape
    out = np.zeros((out_h, out_w), dtype=np.int32)
    if len(region_ids) == 0:
        return out

    # Stack of resized float masks: (out_h, out_w, n_ids)
    acc = np.zeros((out_h, out_w, len(region_ids)), dtype=np.float32)
    for i, rid in enumerate(region_ids):
        mask = (ann_crop == rid).astype(np.float32)
        resized = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        acc[:, :, i] = resized

    idx = np.argmax(acc, axis=-1)
    max_val = np.max(acc, axis=-1)
    for i, rid in enumerate(region_ids):
        out[(idx == i) & (max_val >= threshold)] = rid
    return out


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

    Parameters
    ----------
    slices_3 : (L0, L1, L2) with L0=top, L1=mid, L2=bottom
    n_slices : int
        Number of output slices.
    region_ids : list of int
        Region IDs present in the slices.
    invert : bool
        If True, output slice 0 = bottom, n_slices-1 = top.
    threshold : float
        Below this blended value, pixel is set to 0.

    Returns
    -------
    (n_slices, H, W) int32 volume.
    """
    L0, L1, L2 = slices_3
    out_h, out_w = L0.shape[:2]
    volume = np.zeros((n_slices, out_h, out_w), dtype=np.int32)
    if len(region_ids) == 0:
        return volume

    # Normalized position along Z: 0 = top, 1 = bottom (before invert)
    for t in range(n_slices):
        pos = t / max(1, n_slices - 1)
        if invert:
            pos = 1.0 - pos
        # Weights for top (L0), mid (L1), bottom (L2). Mid at pos=0.5.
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
