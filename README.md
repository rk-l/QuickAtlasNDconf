# QuickAtlas v13

Napari-based brain atlas registration and cell counting tool for fluorescence microscopy.

Registers a target (overview) image to the Allen CCF mouse brain atlas, builds 3D region volumes, and counts Cellpose-detected cells per brain region.

See [docs/v13_changelog.md](docs/v13_changelog.md) for improvements over v12.

## Requirements

- Python 3.11
- [Conda](https://docs.conda.io/) (recommended)
- Allen CCF atlas data (`ccf_data/` folder — see below)
- [pvcount](../pvcount/) — sibling package for cell counting (Tab 6)

### CCF atlas data

The `ccf_data/` directory must contain:

```
ccf_data/
  ara_nissl_25.nrrd          # Nissl template (25 µm) — preferred
  average_template_25.nrrd   # Average template (25 µm)
  annotation_25.nrrd         # Region annotation (25 µm)
  annotation_10.nrrd         # (optional) High-res annotation (10 µm)
  ontology.json              # Region hierarchy / names
  region_meshes_25um.npz     # (optional) precomputed region surfaces — see below
```

Download from the [Allen Brain Atlas](https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/).

### Optional: CCF region meshes (v13.3)

Precompute once for faster/cleaner Tab 3/4 region boundaries (plane ∩ mesh → warp vertices → raster):

```bash
conda activate quickatlas
cd v13
python tools/build_ccf_region_meshes.py \
  --annotation ../ccf_data/annotation_25.nrrd \
  --out ../ccf_data/region_meshes_25um.npz \
  --resolution-um 25 --step-size 1
```

Then enable **CCF mesh polygons** in Tab 4 (and optionally Tab 3 rebuild). Without the NPZ, the app keeps the raster + vector-smooth path.
## Setup

```bash
# Create environment and install dependencies
bash setup_env.sh

# Or manually:
conda create -n quickatlas python=3.11 -y
conda run -n quickatlas pip install -r requirements.txt
```

## Launch

```bash
bash run.sh

# With custom CCF path or pre-loaded images:
bash run.sh --ccf /path/to/ccf_data
bash run.sh --target overview.nd2 --input zstack.nd2
bash run.sh --project mysample.quickatlas
```

## Workflow

The application is organised into 7 tabs that are used in sequence:

| Tab | Name | Purpose |
|-----|------|---------|
| 0 | Composite | Load target (overview) and input (Z-stack) ND2 files; build composite image |
| 1 | Affine | Extract atlas slice; adjust position, rotation, and scale to match target |
| 2 | Nonlinear | Place landmark pairs for nonlinear (Delaunay) warp refinement |
| 3 | Regions | Browse CCF ontology; select brain regions of interest |
| 4 | Volume | Build 3D annotation volume covering the input Z-stack |
| 5 | Overlap | Map volume onto input Z-stack; export overlay NPZ for counting |
| 6 | PVcount | Load Cellpose masks + overlay; count cells per region; export CSV |

### Tab 0 — Composite

- Load a 2D overview image (**Target**) and a Z-stack (**Input**).
- Select the correct fluorescence **Channel** index (0-based) for multi-channel ND2 files.
- CLAHE contrast enhancement is available as an optional toggle (off by default).
- Click **Create Composite** to align the two images spatially.

### Tab 1 — Affine

- Adjust **Z (A-P)**, **Y (D-V)**, **X (L-R)** position, rotation angles, scale, and 2D offset on the composite.
- Atlas slice updates live as you change parameters.
- **Auto-compute Z** for volume building is in Tab 4.

### Tab 2 — Nonlinear

- Add **Marker Source** points on the atlas and **Marker Target** points on the composite image.
- Click **Apply Warp** to compute a Delaunay-based nonlinear deformation.
- Save/load marker sets as JSON for reproducibility.

### Tab 3 — Regions

- Build annotation in composite space, then search and multi-select regions **present in the current slice** (flat list with CCF names).
- Selection is saved in `_markers.json` and project files.

### Tab 0 — Project

- **Save Project / Open Project** (`.quickatlas`): paths, affine, markers, region selection, Tab 4/5 options.
- Sidecar `_affine.json` / `_markers.json` next to Input remain supported.

### Tab 4 — Volume

- Set Z-coordinate range (top / target / bottom in atlas voxel units).
- Choose build mode: **Full Sample** (all slices) or **3-Slice Preview** (fast Z-interpolation).
- Enable **Smooth contours** for sub-pixel smooth region boundaries.
- Optional **10 µm** atlas resolution for higher anatomical detail.

### Tab 5 — Overlap

- Maps the 3D volume onto the input Z-stack coordinate space.
- Z slices are assigned using absolute µm positions from ND2 metadata when available,
  falling back to index-proportional mapping otherwise.
- Exports `*_overlay.npz` (used by Tab 6 and `pvcount`).

### Tab 6 — PVcount

- Load Cellpose segmentation masks (`.npy`) and the overlay NPZ from Tab 5.
- **Intensity filter**: when enabled, applied automatically on **Run count** (preview via Apply).
- Count cells per region; export summary CSV and per-cell CSV.
- Optional verification PNG pack (off by default).

## File outputs

| File | Description |
|------|-------------|
| `*_overlay.npz` | 3D region mask + input intensity (Tab 5) |
| `*_counts.csv` | Per-region cell counts + volumes (Tab 6) |
| `*_percell.csv` | Per-cell: region, size, mean intensity, centroid (Tab 6) |
| `*.quickatlas` | Project file: paths + params (Tab 0) |
| `*_markers.json` | Affine + markers + selected region IDs |
| `*_affine.json` | Affine params only (Tab 1) |

## Dependencies

See `requirements.txt`. Key packages:

- [napari](https://napari.org/) — viewer
- numpy, scipy, opencv-python-headless — image processing
- nd2 — ND2 file reading
- pynrrd — NRRD atlas loading
- [pvcount](../pvcount/) — cell counting backend (Tab 6)
