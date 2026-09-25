# QuickAtlas v13 — changelog vs v12

Implemented improvements from `v12/docs/v12_functionality_review.md`:

## P0 — Data accuracy
- Tab 2: markers sync to `state` on every point add/move/delete
- Tab 4: explicit UI when Smooth / Morphology cannot apply; morphology works with Tab 3 selection on Full Sample
- Tab 6: intensity filter applied automatically on Run count when checkbox is ON
- Tab 5: `has_z_metadata` flag (Z=0 µm is valid); no longer uses `z_ref_um != 0` sentinel
- Tab 5: overlay NPZ stale indicator after mask offset changes; warning before Tab 6 count
- Tab 4/5: confirmation dialogs for 3-Slice Preview volumes

## P1 — Workflow
- Project file `.quickatlas` (Tab 0 Save/Open Project): paths, affine, markers, regions, Tab 4/5 prefs
- Tab 3: stale annotation banner after warp; `selected_region_ids` in markers JSON
- Volume invalidation when affine / markers / regions change
- Tab 6: fixed pvcount import error message; `QUICKATLAS_PVCOUNT_PATH`; cursor counts via region ID layers
- CLI: `--project`, `--affine`, `--markers`
- `requirements.txt`: `pynrrd` (not `nrrd`), `pytest` added

## Performance (v13.1)

- **Batch affine extract**: Tab 4 Full Sample uses one `map_coordinates` call for all Z slices (`extract_slices_batch`), then parallel post-process (resize / warp / crop).
- **Parallel smooth resize / warp**: per-region `cv2.resize` / `remap` parallelized when ≥4 regions selected (thread cap avoids oversubscription with slice workers).

## Contour smoothing (v13.2 → vector; v13.3.1 upsample; v13.3.2 QuickNII sampling)

- **Scope**: brain-region partition boundaries only (not overall atlas shape, not Tab 2)
- **v13.2**: on-the-fly vectorization at current resolution
- **v13.3.1**: Tab 4 vector resize (contour→scale→fill)
- **v13.3.2 QuickNII-style**: Tab 1 / Tab 4 sample the oblique cut **at display
  resolution** (same FOV, denser grid) instead of extract@25µm then NEAREST-upscale.
  That matches QuickNII’s plane sampler and removes the blocky “stair stretch”.
- **v13.3.3 display**: QuickNII’s Flash UI bilinear-stretches the *colored* atlas
  bitmap. Label IDs stay nearest; Tab 1/3 show **Atlas Overlay** (colorize at
  25 µm, ``INTER_LINEAR`` to composite). Outer silhouette uses a simplified
  union contour + alpha (voxel stairs on the brain/background edge).
- CCF source labels remain voxelized at 25 µm; denser sampling makes stairs ≤1 display pixel

## CCF mesh polygons (v13.3)

Separate preprocess + runtime pipeline (optional):

1. **Offline**: `tools/build_ccf_region_meshes.py` → `ccf_data/region_meshes_25um.npz`
   (marching cubes per region ID, Y-flipped like `Atlas.annotation`)
2. **Runtime**: plane ∩ mesh → UV polygons → display/offset → forward nonlinear warp on vertices → `fillPoly`
3. Tab 4: **CCF mesh polygons (precomputed)** (needs Tab 3 selection; 25 µm asset)
4. Tab 3: optional **Rebuild from CCF meshes**
5. Fallback: existing raster extract + vector-smooth when NPZ missing / checkbox off

I/O formats (markers JSON, overlay NPZ keys) unchanged.

## Region image export (v13.3.4)

- Tab 5 **Save Extracted Region Images**: writes `{input}_extracted/` next to Input
  - After 3D Extract: `combined.tif` (multipage Z, Input×mask) and
    `{acronym}_{id}.tif` per selected region
  - Else after 2D Overlap: `combined_cropped.tif`

## Unchanged (by design)
