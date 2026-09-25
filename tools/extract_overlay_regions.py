#!/usr/bin/env python3
"""Find *_overlay.npz under a folder and write multipage TIFFs per region ID.

Usage:
  python extract_overlay_regions.py /path/to/folder
  python extract_overlay_regions.py /path/to/folder --out /path/to/out
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile

# AUDp / A1 layer IDs
REGION_IDS = [251, 735, 816, 847, 954, 1005]
ACRONYM = {
    251: "AUDp2_3",
    735: "AUDp1",
    816: "AUDp4",
    847: "AUDp5",
    954: "AUDp6a",
    1005: "AUDp6b",
}


def extract_one(npz_path: Path, out_root: Path) -> None:
    d = np.load(npz_path, allow_pickle=False)
    if "input_3d" not in d or "region_mask_3d" not in d:
        print(f"  skip (missing keys): {npz_path.name}")
        return

    inp = np.asarray(d["input_3d"])
    mask = np.asarray(d["region_mask_3d"])
    if inp.shape != mask.shape:
        print(f"  skip (shape mismatch {inp.shape} vs {mask.shape}): {npz_path.name}")
        return

    stem = npz_path.stem.replace("_overlay", "")
    out_dir = out_root / f"{stem}_extracted"
    out_dir.mkdir(parents=True, exist_ok=True)

    # combined (any of the requested IDs)
    want = np.isin(mask, REGION_IDS)
    combined = np.where(want, inp, 0).astype(np.uint8)
    tifffile.imwrite(out_dir / "combined.tif", combined, photometric="minisblack")
    print(f"  wrote {out_dir / 'combined.tif'}  shape={combined.shape}")

    for rid in REGION_IDS:
        sub = mask == rid
        if not np.any(sub):
            print(f"  skip ID {rid} (empty)")
            continue
        stack = np.where(sub, inp, 0).astype(np.uint8)
        name = f"{ACRONYM.get(rid, 'ID')}_{rid}.tif"
        tifffile.imwrite(out_dir / name, stack, photometric="minisblack")
        print(f"  wrote {out_dir / name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="Search folder for *_overlay.npz")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output parent (default: same folder as each NPZ)",
    )
    args = ap.parse_args()
    folder = args.folder.expanduser().resolve()
    files = sorted(folder.rglob("*_overlay.npz"))
    if not files:
        print(f"No *_overlay.npz under {folder}")
        return

    print(f"Found {len(files)} NPZ(s)")
    for npz in files:
        print(npz.name)
        out_root = args.out.expanduser().resolve() if args.out else npz.parent
        extract_one(npz, out_root)


if __name__ == "__main__":
    main()
