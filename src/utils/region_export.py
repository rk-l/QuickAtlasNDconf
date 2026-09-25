"""Export extracted region images as TIFF (masked Input stacks / 2D crops)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import tifffile


def masked_stack(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return *volume* with voxels outside *mask* set to 0 (same shape)."""
    vol = np.asarray(volume)
    m = np.asarray(mask) > 0
    if vol.ndim != 3 or m.shape != vol.shape:
        raise ValueError(f"shape mismatch: volume {vol.shape} vs mask {m.shape}")
    out = np.where(m, vol, 0)
    if out.dtype != np.uint8:
        mx = float(out.max()) if out.size else 0.0
        if mx > 255:
            out = (out.astype(np.float32) / mx * 255.0).astype(np.uint8)
        else:
            out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def _safe_name(acr: str, rid: int) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (acr or "ID"))
    return f"{safe}_{rid}"


def _write_tif(path: Path, arr: np.ndarray) -> None:
    """Write 2D or (Z,H,W) / (H,W,3) array as TIFF (multipage when Z>1)."""
    data = np.asarray(arr)
    if data.ndim == 3 and data.shape[-1] in (3, 4):
        # HxWxC RGB(A) — single page photometric RGB
        tifffile.imwrite(str(path), data, photometric="rgb")
    elif data.ndim == 3:
        # Z,H,W stack
        tifffile.imwrite(str(path), data, photometric="minisblack")
    else:
        tifffile.imwrite(str(path), data, photometric="minisblack")


def save_extracted_region_images(
    out_dir: Path | str,
    stem: str,
    *,
    input_3d: Optional[np.ndarray] = None,
    mask_3d: Optional[np.ndarray] = None,
    mask_ids_3d: Optional[np.ndarray] = None,
    region_ids: Optional[Sequence[int]] = None,
    cropped_rgb: Optional[np.ndarray] = None,
    region_name_of: Optional[Callable[[int], str]] = None,
    region_acronym_of: Optional[Callable[[int], str]] = None,
) -> List[str]:
    """Write extracted-region TIFFs. Returns paths relative to *out_dir*.

    Prefers 3D extract (masked Input Z-stack, multipage). Falls back to 2D
    ``cropped_rgb``. When ``mask_ids_3d`` is available, also writes one stack
    per region ID.
    """
    del region_name_of  # reserved for future metadata; acronym used in filenames
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folder = out / f"{stem}_extracted"
    folder.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    def _acr(rid: int) -> str:
        if region_acronym_of is not None:
            return region_acronym_of(rid)
        return "ID"

    def _rel(name: str) -> str:
        return str(Path(folder.name) / name)

    # --- 3D extract path ---
    if input_3d is not None and mask_3d is not None:
        m_bin = np.asarray(mask_3d) > 0
        stack = masked_stack(input_3d, m_bin)
        name = "combined.tif"
        _write_tif(folder / name, stack)
        written.append(_rel(name))

        ids_vol = mask_ids_3d
        if ids_vol is None and region_ids is not None and len(region_ids) == 1:
            rid = int(region_ids[0])
            name = f"{_safe_name(_acr(rid), rid)}.tif"
            _write_tif(folder / name, stack)
            written.append(_rel(name))
        elif ids_vol is not None:
            ids_vol = np.asarray(ids_vol)
            want = (
                [int(x) for x in region_ids]
                if region_ids is not None
                else [int(x) for x in np.unique(ids_vol) if int(x) > 0]
            )
            for rid in want:
                sub = ids_vol == rid
                if not np.any(sub):
                    continue
                stack_r = masked_stack(input_3d, sub)
                name = f"{_safe_name(_acr(rid), rid)}.tif"
                _write_tif(folder / name, stack_r)
                written.append(_rel(name))
        return written

    # --- 2D cropped RGB fallback ---
    if cropped_rgb is not None:
        rgb = np.asarray(cropped_rgb)
        if rgb.ndim == 2:
            data = rgb
        elif rgb.ndim == 3 and rgb.shape[2] >= 3:
            data = rgb[:, :, :3]
        else:
            data = rgb
        name = "combined_cropped.tif"
        _write_tif(folder / name, data)
        written.append(_rel(name))
        return written

    return written
