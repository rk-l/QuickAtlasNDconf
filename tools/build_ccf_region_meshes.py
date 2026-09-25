#!/usr/bin/env python3
"""Build precomputed CCF region surface meshes for the polygon pipeline.

Example::

    conda activate quickatlas
    python tools/build_ccf_region_meshes.py \\
        --annotation ../ccf_data/annotation_25.nrrd \\
        --out ../ccf_data/region_meshes_25um.npz \\
        --resolution-um 25 --step-size 1

Use ``--max-regions 20`` for a quick smoke build.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import nrrd
from skimage.measure import marching_cubes

# Allow `python tools/build_...` from v13/
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.region_meshes import RegionMeshStore, build_store_from_meshes  # noqa: E402


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotation", type=Path, required=True,
                   help="CCF annotation NRRD (will Y-flip like Atlas.load_annotation)")
    p.add_argument("--out", type=Path, required=True, help="Output .npz path")
    p.add_argument("--resolution-um", type=float, default=25.0)
    p.add_argument("--step-size", type=int, default=1,
                   help="marching_cubes step_size (2 = coarser/faster)")
    p.add_argument("--min-voxels", type=int, default=50,
                   help="Skip regions with fewer voxels")
    p.add_argument("--max-regions", type=int, default=0,
                   help="If >0, only process this many regions (largest first)")
    p.add_argument("--ids", type=str, default="",
                   help="Comma-separated region IDs (optional filter)")
    return p.parse_args()


def main():
    args = _parse_args()
    print(f"[build] reading {args.annotation} ...", flush=True)
    data, _ = nrrd.read(str(args.annotation))
    vol = data[:, ::-1, :]
    shape = tuple(int(x) for x in vol.shape)
    print(f"[build] shape={shape} (Y-flipped)", flush=True)

    flat = vol.ravel()
    max_id = int(flat.max())
    counts = np.bincount(flat, minlength=max_id + 1)
    ids = np.where(counts >= args.min_voxels)[0]
    ids = ids[ids != 0]

    if args.ids.strip():
        want = {int(x) for x in args.ids.split(",") if x.strip()}
        ids = np.array([i for i in ids if int(i) in want], dtype=np.int64)

    # largest first (progress feels better; also useful with --max-regions)
    ids = ids[np.argsort(-counts[ids])]
    if args.max_regions and args.max_regions > 0:
        ids = ids[: args.max_regions]

    print(
        f"[build] meshing {len(ids)} regions "
        f"(step_size={args.step_size}, min_voxels={args.min_voxels})",
        flush=True,
    )

    meshes = {}
    t0 = time.time()
    for k, rid in enumerate(ids.tolist(), start=1):
        rid = int(rid)
        mask = vol == rid
        try:
            verts, faces, _, _ = marching_cubes(
                mask.astype(np.float32),
                level=0.5,
                step_size=max(1, int(args.step_size)),
                allow_degenerate=False,
            )
        except Exception as e:
            print(f"  [{k}/{len(ids)}] id={rid} SKIP ({e})", flush=True)
            continue
        # skimage returns (z,y,x) for array axes — matches our store convention
        meshes[rid] = (verts.astype(np.float32), faces.astype(np.int32))
        if k % 10 == 0 or k == 1 or k == len(ids):
            elapsed = time.time() - t0
            print(
                f"  [{k}/{len(ids)}] id={rid} "
                f"v={len(verts)} f={len(faces)} "
                f"({elapsed:.0f}s)",
                flush=True,
            )

    store = build_store_from_meshes(
        meshes,
        resolution_um=float(args.resolution_um),
        volume_shape=shape,
    )
    store.save(args.out)
    nbytes = args.out.stat().st_size
    print(
        f"[build] wrote {args.out}  regions={len(store)}  "
        f"verts={store.vertices.shape[0]} faces={store.faces.shape[0]}  "
        f"({nbytes / 1e6:.1f} MB)  total {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
