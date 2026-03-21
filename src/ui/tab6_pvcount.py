"""
Tab 6 — Region-based cell counting (PVcount).

Uses masks (.npy) + overlay (.npz from Tab 5 Overlap) to count cells per region and export CSV.
"""

import sys
import csv
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import cv2

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QTextEdit, QFileDialog, QLineEdit,
    QSpinBox, QDoubleSpinBox, QMessageBox, QCheckBox, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QScrollArea,
)
from qtpy.QtCore import QThread, QObject, Signal, Qt, QCoreApplication
import napari

from ..models.project_state import ProjectState

# Allow importing pvcount from repo root (QuickniiMod3; pvcount is sibling of v10)
_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

try:
    from pvcount.src.io_utils import load_masks, load_overlay, load_ontology
    from pvcount.src.count import count_cells_per_region, region_volumes_voxels
    _PVCOUNT_AVAILABLE = True
except ImportError as e:
    _PVCOUNT_AVAILABLE = False
    _PVCOUNT_IMPORT_ERROR = str(e)



class _CountWorker(QObject):
    """Worker to run count in background; loads overlay, counts cells per region, loads ontology."""
    finished = Signal(object, object, object, object, object, object, object)
    # counts, vols, ontology, error_msg, is_binary, npz_region_ids, per_cell_rows

    def __init__(self, masks_path: Path, overlay_path: Path,
                 ontology_path: Optional[Path] = None,
                 masks_array: Optional[np.ndarray] = None):
        super().__init__()
        self.masks_path = masks_path
        self.overlay_path = overlay_path
        self.ontology_path = ontology_path
        self.masks_array = masks_array  # when set, use instead of loading from path

    def run(self):
        try:
            if self.masks_array is not None:
                masks = np.asarray(self.masks_array, dtype=np.uint16)
            else:
                masks = load_masks(self.masks_path)
            region_mask, input_3d, npz_region_ids = load_overlay(self.overlay_path)
        except Exception as e:
            self.finished.emit({}, {}, None, str(e), False, None, [])
            return
        if masks.shape != region_mask.shape:
            self.finished.emit({}, {}, None,
                               f"Shape mismatch: {masks.shape} vs {region_mask.shape}",
                               False, None, [])
            return
        unique_vals = set(int(x) for x in np.unique(region_mask))
        is_binary = unique_vals <= {0, 1}
        counts = count_cells_per_region(masks, region_mask)
        vols = region_volumes_voxels(region_mask)
        ontology = None
        if self.ontology_path and self.ontology_path.exists():
            try:
                ontology = load_ontology(self.ontology_path)
            except Exception:
                pass
        ids_list = [int(x) for x in npz_region_ids] if npz_region_ids is not None and npz_region_ids.size else None

        # Per-cell stats — normalise intensity to per-slice [0-255] for consistency with filter
        intensity = _normalize_intensity_0_255(input_3d) if input_3d is not None else None
        try:
            per_cell_rows = _compute_per_cell_stats(masks, region_mask, intensity)
        except Exception:
            per_cell_rows = []

        self.finished.emit(counts, vols, ontology, None, is_binary, ids_list, per_cell_rows)


def _normalize_intensity_0_255(arr: np.ndarray) -> np.ndarray:
    """Normalize intensity volume to [0,255] float32 per slice. Used by intensity filter worker."""
    arr = np.asarray(arr, dtype=np.float32)
    # Per-slice min/max in one pass (axis=1,2)
    flat = arr.reshape(arr.shape[0], -1)
    mn = flat.min(axis=1, keepdims=True)
    mx = flat.max(axis=1, keepdims=True)
    span = mx - mn
    span[span <= 0] = 1.0  # avoid div by zero
    out = (flat - mn) / span * 255.0
    return out.reshape(arr.shape)


def _load_intensity_file(path: str, shape: tuple) -> np.ndarray:
    """Load intensity volume from path; normalize to [0,255] float32 per slice. Same shape as masks."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Intensity image not found: {path}")
    suf = p.suffix.lower()
    if suf in (".tif", ".tiff"):
        try:
            import tifffile
            arr = tifffile.imread(str(p))
        except ImportError:
            raise ValueError("TIFF intensity requires tifffile: pip install tifffile")
    else:
        arr = np.load(p)
    arr = np.asarray(arr)
    if arr.shape != shape:
        raise ValueError(f"Intensity shape {arr.shape} must match masks shape {shape}")
    return _normalize_intensity_0_255(arr)


def _compute_per_cell_stats(
    masks: np.ndarray,
    region_mask: np.ndarray,
    intensity: Optional[np.ndarray] = None,
) -> list:
    """Compute per-cell stats: cell_id, region_id, size_voxels, mean_intensity, centroid.

    Uses scipy vectorised operations (no Python loop over cells).
    region_id is determined by the atlas region at each cell's centroid voxel.
    intensity should be float32 [0-255] or None.
    """
    from scipy.ndimage import center_of_mass, mean as ndimage_mean

    flat = masks.ravel().astype(np.int64)
    max_id = int(flat.max())
    if max_id <= 0:
        return []

    unique_ids = [int(x) for x in np.unique(flat) if x > 0]
    if not unique_ids:
        return []

    # Size per cell — O(n) bincount
    size_arr = np.bincount(flat, minlength=max_id + 1)

    # Centroids — scipy batch (no Python loop)
    centroids = center_of_mass(masks > 0, masks, unique_ids)
    if len(unique_ids) == 1:
        centroids = [centroids]

    # Mean intensity — scipy batch
    if intensity is not None:
        mean_int_list = ndimage_mean(
            intensity.astype(np.float64), masks, unique_ids
        )
        if len(unique_ids) == 1:
            mean_int_list = [mean_int_list]
    else:
        mean_int_list = [None] * len(unique_ids)

    nz, ny, nx = region_mask.shape
    rows = []
    for i, cid in enumerate(unique_ids):
        c = centroids[i]
        cz = int(min(max(round(c[0]), 0), nz - 1))
        cy = int(min(max(round(c[1]), 0), ny - 1))
        cx = int(min(max(round(c[2]), 0), nx - 1))
        rid = int(region_mask[cz, cy, cx])
        mi = mean_int_list[i]
        rows.append({
            "cell_id":        cid,
            "region_id":      rid,
            "size_voxels":    int(size_arr[cid]),
            "mean_intensity": round(float(mi), 2) if mi is not None else "",
            "centroid_z":     round(float(c[0]), 2),
            "centroid_y":     round(float(c[1]), 2),
            "centroid_x":     round(float(c[2]), 2),
        })
    return rows


def _compute_local_contrast_keep(    masks: np.ndarray,
    intensity: np.ndarray,
    ring_radius: int,
    min_ratio: float,
) -> set:
    """Return set of instance IDs whose mean intensity >= local background mean * min_ratio.

    For each instance, the local background is the annular ring of background pixels
    (masks==0) within ring_radius pixels of the cell, attributed to the nearest cell
    via Euclidean Distance Transform — one EDT per slice instead of one dilate per cell.
    Stats are aggregated across all slices before the ratio test.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.ndimage import sum as ndi_sum

    cell_sum: dict = {}
    cell_cnt: dict = {}
    bg_sum:   dict = {}
    bg_cnt:   dict = {}

    nz = masks.shape[0]
    for z in range(nz):
        m = masks[z]
        img = intensity[z].astype(np.float64)

        uids = [int(x) for x in np.unique(m) if x != 0]
        if not uids:
            continue

        # Vectorised cell stats: single scipy scan over all labels at once
        ones = np.ones(m.shape, dtype=np.int8)
        c_sums = ndi_sum(img, labels=m, index=uids)
        c_cnts = ndi_sum(ones,  labels=m, index=uids)
        for uid, cs, cc in zip(uids, c_sums, c_cnts):
            cell_sum[uid] = cell_sum.get(uid, 0.0) + float(cs)
            cell_cnt[uid] = cell_cnt.get(uid, 0)   + int(cc)

        # Background ring via EDT — one EDT per slice instead of N dilations
        # Input convention for EDT: 0=cell (feature), 1=background (gets distance computed).
        # dist[bg_px] = distance to nearest cell; nearest_idx points to nearest cell pixel.
        bg_input = (m == 0).astype(np.uint8)
        dist, nearest_idx = distance_transform_edt(bg_input, return_indices=True)
        # ring: background pixels within ring_radius of any cell
        ring_mask = (m == 0) & (dist <= ring_radius) & (dist > 0)
        if not ring_mask.any():
            continue

        # Nearest cell ID for each ring pixel via precomputed EDT indices
        ring_cell_ids = m[nearest_idx[0], nearest_idx[1]][ring_mask].astype(np.int64)
        ring_vals     = img[ring_mask]

        # Vectorised accumulation with bincount
        max_id = int(ring_cell_ids.max()) + 1
        bs = np.bincount(ring_cell_ids, weights=ring_vals, minlength=max_id)
        bc = np.bincount(ring_cell_ids,                   minlength=max_id)
        for uid in uids:
            if uid < max_id and bc[uid] > 0:
                bg_sum[uid] = bg_sum.get(uid, 0.0) + bs[uid]
                bg_cnt[uid] = bg_cnt.get(uid, 0)   + int(bc[uid])

    keep = set()
    for rid in cell_sum:
        cm = cell_sum[rid] / max(cell_cnt[rid], 1)
        bm = bg_sum[rid] / bg_cnt[rid] if bg_cnt.get(rid, 0) > 0 else cm
        if bm <= 0 or cm >= bm * min_ratio:
            keep.add(rid)
    return keep


def _default_overlay_path(state: ProjectState) -> str:
    """Suggested overlay path: same dir as input, stem_overlay.npz."""
    if not state.input_path:
        return ""
    return str(Path(state.input_path).parent / f"{Path(state.input_path).stem}_overlay.npz")


def _default_masks_path(state: ProjectState) -> str:
    """Suggested masks path: same dir as input, stem_masks.npy (e.g. ..._Stitched_masks.npy)."""
    if not state.input_path:
        return ""
    return str(Path(state.input_path).parent / f"{Path(state.input_path).stem}_masks.npy")


class Tab6Pvcount(QWidget):
    """Tab for running PVcount: masks + overlay → per-region cell counts → CSV."""

    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._counts = {}
        self._vols = {}
        self._ontology = None  # region_id -> {acronym, name}, set at count time
        self._build_ui()

    def _build_ui(self):
        content = QWidget()
        root = QVBoxLayout(content)

        if not _PVCOUNT_AVAILABLE:
            root.addWidget(QLabel("PVcount not available: " + getattr(
                self, "_PVCOUNT_IMPORT_ERROR", "pvcount package not found")))
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(content)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            main = QVBoxLayout(self)
            main.setContentsMargins(0, 0, 0, 0)
            main.addWidget(scroll)
            return

        # --- Inputs ---
        g_input = QGroupBox("Inputs")
        gl = QVBoxLayout(g_input)

        row_m = QHBoxLayout()
        row_m.addWidget(QLabel("Masks (.npy):"))
        self.le_masks = QLineEdit()
        self.le_masks.setPlaceholderText("Cell segmentation ..._masks.npy")
        row_m.addWidget(self.le_masks)
        btn_m = QPushButton("Browse")
        btn_m.clicked.connect(self._browse_masks)
        row_m.addWidget(btn_m)
        gl.addLayout(row_m)

        row_o = QHBoxLayout()
        row_o.addWidget(QLabel("Overlay (.npz):"))
        self.le_overlay = QLineEdit()
        self.le_overlay.setPlaceholderText("From 5. Overlap: ..._overlay.npz")
        row_o.addWidget(self.le_overlay)
        btn_o = QPushButton("Browse")
        btn_o.clicked.connect(self._browse_overlay)
        row_o.addWidget(btn_o)
        gl.addLayout(row_o)

        row_ont = QHBoxLayout()
        row_ont.addWidget(QLabel("Ontology (optional):"))
        self.le_ontology = QLineEdit()
        self.le_ontology.setPlaceholderText("CCF ontology.json or ccf_data dir")
        row_ont.addWidget(self.le_ontology)
        btn_ont = QPushButton("Browse")
        btn_ont.clicked.connect(self._browse_ontology)
        row_ont.addWidget(btn_ont)
        gl.addLayout(row_ont)

        row_int = QHBoxLayout()
        row_int.addWidget(QLabel("Intensity image (optional if overlay has input_3d):"))
        self.le_intensity = QLineEdit()
        self.le_intensity.setPlaceholderText("Fallback: same shape as masks. If overlay NPZ has input_3d, that is used.")
        row_int.addWidget(self.le_intensity)
        btn_int = QPushButton("Browse")
        btn_int.clicked.connect(self._browse_intensity)
        row_int.addWidget(btn_int)
        gl.addLayout(row_int)

        root.addWidget(g_input)

        # --- Intensity filter (local contrast) ---
        g_int = QGroupBox("Intensity filter (exclude dim cells)")
        gil = QVBoxLayout(g_int)

        lbl_desc = QLabel(
            "Each cell is compared to the background ring around it.\n"
            "Cells dimmer than their surroundings can be excluded (likely artefacts)."
        )
        lbl_desc.setWordWrap(True)
        gil.addWidget(lbl_desc)

        self.chk_intensity_filter = QCheckBox(
            "Exclude cells dimmer than local background"
        )
        self.chk_intensity_filter.setToolTip(
            "For each cell instance: compare its mean intensity to the surrounding\n"
            "background ring. Exclude if cell_mean < bg_mean × Min ratio.\n"
            "Requires intensity source (overlay input_3d, project Input 3D, or file)."
        )
        gil.addWidget(self.chk_intensity_filter)

        row_param = QHBoxLayout()
        row_param.addWidget(QLabel("Min ratio (cell/BG):"))
        self.sb_contrast_ratio = QDoubleSpinBox()
        self.sb_contrast_ratio.setRange(0.50, 2.00)
        self.sb_contrast_ratio.setValue(1.00)
        self.sb_contrast_ratio.setSingleStep(0.05)
        self.sb_contrast_ratio.setDecimals(2)
        self.sb_contrast_ratio.setToolTip(
            "Minimum ratio of cell mean / background mean to keep a cell.\n"
            "1.00 = keep only cells at least as bright as their surroundings.\n"
            "0.80 = allow cells up to 20% dimmer than surroundings.\n"
            "Typical publication threshold: 0.90–1.00."
        )
        row_param.addWidget(self.sb_contrast_ratio)
        row_param.addWidget(QLabel("BG sampling range (px):"))
        self.sb_ring_radius = QSpinBox()
        self.sb_ring_radius.setRange(1, 30)
        self.sb_ring_radius.setValue(5)
        self.sb_ring_radius.setToolTip(
            "How far (pixels) from the cell boundary to sample background intensity.\n"
            "Should be ≈ 1–2× the typical cell radius."
        )
        row_param.addWidget(self.sb_ring_radius)
        gil.addLayout(row_param)

        self.btn_apply_contrast = QPushButton("Apply local contrast filter")
        self.btn_apply_contrast.setToolTip(
            "Compute per-cell brightness vs. surrounding background.\n"
            "Uses EDT (fast) — one pass per slice regardless of cell count."
        )
        self.btn_apply_contrast.clicked.connect(self._apply_local_contrast_filter)
        gil.addWidget(self.btn_apply_contrast)

        self.lbl_contrast_result = QLabel("")
        self.lbl_contrast_result.setWordWrap(True)
        gil.addWidget(self.lbl_contrast_result)

        root.addWidget(g_int)

        # Cached for intensity filter
        self._masks_raw = None
        self._masks_for_count = None

        # --- Masks cleanup / edit ---
        g_masks = QGroupBox("Masks cleanup / edit")
        gml = QVBoxLayout(g_masks)
        gml.addWidget(QLabel(
            "Masks are instance labels (0=background, 1..N=cell instances). "
            "You can remove tiny instances by voxel count, or edit masks in Napari and save."
        ))

        row_minvox = QHBoxLayout()
        row_minvox.addWidget(QLabel("Remove instances smaller than (voxels):"))
        self.sb_min_voxels = QSpinBox()
        self.sb_min_voxels.setRange(0, 10_000_000)
        self.sb_min_voxels.setValue(0)
        self.sb_min_voxels.setToolTip("Instance labels: any instance ID with voxel count < threshold will be set to 0.")
        row_minvox.addWidget(self.sb_min_voxels)
        gml.addLayout(row_minvox)

        row_mbtn = QHBoxLayout()
        self.btn_filter_masks = QPushButton("Filter small instances → Save new masks.npy")
        self.btn_filter_masks.setToolTip("Loads masks from the current path, removes small instances, saves a new .npy, and updates Masks path.")
        self.btn_filter_masks.clicked.connect(self._filter_small_instances_save)
        row_mbtn.addWidget(self.btn_filter_masks)
        self.btn_save_masks = QPushButton("Save edited masks from viewer")
        self.btn_save_masks.setToolTip("Saves the current 'PVcount Masks' labels layer as a new .npy and updates Masks path.")
        self.btn_save_masks.clicked.connect(self._save_masks_from_viewer)
        row_mbtn.addWidget(self.btn_save_masks)
        gml.addLayout(row_mbtn)

        root.addWidget(g_masks)

        # --- Run & Export ---
        row_btn = QHBoxLayout()
        self.btn_run = QPushButton("Run count")
        self.btn_run.clicked.connect(self._run_count)
        row_btn.addWidget(self.btn_run)
        self.btn_export = QPushButton("Export summary CSV")
        self.btn_export.clicked.connect(self._export_csv)
        self.btn_export.setEnabled(False)
        row_btn.addWidget(self.btn_export)
        self.btn_export_percell = QPushButton("Export per-cell CSV")
        self.btn_export_percell.setToolTip(
            "One row per cell: cell_id, region_id, size_voxels, mean_intensity, centroid (z,y,x)."
        )
        self.btn_export_percell.clicked.connect(self._export_per_cell_csv)
        self.btn_export_percell.setEnabled(False)
        row_btn.addWidget(self.btn_export_percell)
        root.addLayout(row_btn)

        # Count results table (region_id, acronym, name, count editable; optional volume)
        self.table_counts = QTableWidget()
        self.table_counts.setHorizontalHeaderLabels(["region_id", "acronym", "name", "count"])
        self.table_counts.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_counts.cellChanged.connect(self._on_table_cell_changed)
        root.addWidget(self.table_counts)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(220)
        root.addWidget(self.info)
        root.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        main = QVBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.addWidget(scroll)

    def _suggest_masks_out_path(self, suffix: str) -> str:
        """Default save path for derived masks: same dir + original stem + suffix."""
        src = self.le_masks.text().strip()
        if src:
            p = Path(src)
            return str(p.parent / f"{p.stem}{suffix}.npy")
        if self.state.input_path:
            p = Path(self.state.input_path)
            return str(p.parent / f"{p.stem}{suffix}.npy")
        return ""

    def _count_instance_voxels(self, masks: np.ndarray) -> np.ndarray:
        """Return counts per instance ID (index = ID). Assumes integer labels."""
        if masks.size == 0:
            return np.zeros((1,), dtype=np.int64)
        flat = masks.ravel()
        max_id = int(flat.max())
        return np.bincount(flat.astype(np.int64), minlength=max_id + 1)

    def _filter_small_instances(self, masks: np.ndarray, min_voxels: int) -> Tuple[np.ndarray, int]:
        """Set instance IDs with voxel count < min_voxels to 0. Returns (filtered, n_removed_ids)."""
        if min_voxels <= 0:
            return masks, 0
        counts = self._count_instance_voxels(masks)
        # exclude background id 0 from removal logic
        small = counts < int(min_voxels)
        small[0] = False
        n_removed = int(np.count_nonzero(small))
        if n_removed == 0:
            return masks, 0
        lut = np.arange(counts.size, dtype=masks.dtype)
        lut[small] = 0
        return lut[masks], n_removed

    def _filter_small_instances_save(self):
        path = self.le_masks.text().strip()
        if not path or not Path(path).exists():
            QMessageBox.warning(self, "Masks", "Enter a valid masks (.npy) path first.")
            return
        try:
            masks = load_masks(Path(path))
        except Exception as e:
            QMessageBox.critical(self, "Load masks", str(e))
            return
        min_vox = int(self.sb_min_voxels.value())
        filtered, n_removed = self._filter_small_instances(masks, min_vox)

        default = self._suggest_masks_out_path(f"_minvox{min_vox}")
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save filtered masks", default, "NumPy (*.npy);;All (*)"
        )
        if not out_path:
            return
        np.save(out_path, filtered)
        self.le_masks.setText(out_path)
        self.info.append(f"Filtered masks saved: {out_path}\n  removed_instance_ids={n_removed}  min_voxels={min_vox}")
        QMessageBox.information(self, "Masks", f"Saved filtered masks:\n{out_path}")

    def _save_masks_from_viewer(self):
        name = "PVcount Masks"
        if name not in self.viewer.layers:
            QMessageBox.warning(self, "Masks", "Load masks into viewer first (PVcount Masks layer not found).")
            return
        layer = self.viewer.layers[name]
        try:
            data = np.asarray(layer.data)
        except Exception as e:
            QMessageBox.critical(self, "Masks", f"Failed to read layer data: {e}")
            return
        default = self._suggest_masks_out_path("_edited")
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save edited masks", default, "NumPy (*.npy);;All (*)"
        )
        if not out_path:
            return
        np.save(out_path, data)
        self.le_masks.setText(out_path)
        self.info.append(f"Edited masks saved: {out_path}")
        QMessageBox.information(self, "Masks", f"Saved edited masks:\n{out_path}")

    def _browse_masks(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Masks", self.le_overlay.text() or "", "NumPy (*.npy);;All (*)")
        if path:
            self.le_masks.setText(path)

    def _browse_overlay(self):
        default = _default_overlay_path(self.state) or ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Overlay NPZ", default, "NumPy Archive (*.npz);;All (*)")
        if path:
            self.le_overlay.setText(path)

    def _browse_ontology(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Ontology", "", "JSON (*.json);;All (*)")
        if path:
            self.le_ontology.setText(path)

    def _browse_intensity(self):
        default = self.le_masks.text().strip() or ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Intensity image", default, "NumPy (*.npy);;All (*)")
        if path:
            self.le_intensity.setText(path)

    def _load_intensity(self, masks: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        """Load intensity from available sources (overlay NPZ, project input, file).
        Returns (intensity_float32, source_description) or (None, "").
        """
        overlay_path = self.le_overlay.text().strip()
        intensity_path = self.le_intensity.text().strip()
        intensity = None
        source = ""
        if overlay_path and Path(overlay_path).exists():
            try:
                _, input_3d, _ = load_overlay(Path(overlay_path))
                if input_3d is not None and getattr(input_3d, "shape", None) == masks.shape:
                    intensity = _normalize_intensity_0_255(input_3d)
                    source = "overlay input_3d"
            except Exception:
                pass
        if intensity is None and (
            self.state.input_image is not None
            and self.state.input_image.shape == masks.shape
        ):
            intensity = _normalize_intensity_0_255(self.state.input_image)
            source = "project Input 3D"
        if intensity is None and intensity_path and Path(intensity_path).exists():
            try:
                intensity = _load_intensity_file(intensity_path, masks.shape)
                source = "intensity file"
            except Exception as e:
                QMessageBox.critical(self, "Load intensity", str(e))
        return intensity, source

    def _apply_local_contrast_filter(self):
        """Load masks + intensity, compute per-cell local contrast, update filtered masks layer."""
        masks_path = self.le_masks.text().strip()
        if not masks_path or not Path(masks_path).exists():
            QMessageBox.warning(self, "Masks", "Set a valid masks (.npy) path first.")
            return

        self.btn_apply_contrast.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.lbl_contrast_result.setText("Loading…")
        QCoreApplication.processEvents()

        try:
            masks = load_masks(Path(masks_path))
        except Exception as e:
            self.btn_apply_contrast.setEnabled(True)
            self.progress.setVisible(False)
            self.lbl_contrast_result.setText("")
            QMessageBox.critical(self, "Load masks", str(e))
            return

        intensity, source = self._load_intensity(masks)
        if intensity is None:
            self.btn_apply_contrast.setEnabled(True)
            self.progress.setVisible(False)
            self.lbl_contrast_result.setText("")
            QMessageBox.warning(
                self, "Intensity",
                "Intensity source not found.\n"
                "Options:\n"
                "1) Run Tab 5 'Extract Region → Input Overlay' (saves overlay NPZ with input_3d)\n"
                "2) Project Input image shape must match masks shape\n"
                "3) Set intensity image path manually"
            )
            return

        min_ratio = self.sb_contrast_ratio.value()
        ring_radius = int(self.sb_ring_radius.value())

        self._masks_raw = masks
        n_total = int(np.max(masks))

        # Run in background thread to avoid blocking UI
        class _FilterWorker(QObject):
            finished = Signal(object)

            def __init__(self, masks, intensity, ring_radius, min_ratio):
                super().__init__()
                self._masks = masks
                self._intensity = intensity
                self._ring_radius = ring_radius
                self._min_ratio = min_ratio

            def run(self):
                keep = _compute_local_contrast_keep(
                    self._masks, self._intensity,
                    self._ring_radius, self._min_ratio,
                )
                self.finished.emit(keep)

        self._filter_worker = _FilterWorker(masks, intensity, ring_radius, min_ratio)
        self._filter_thread = QThread()
        self._filter_worker.moveToThread(self._filter_thread)
        self._filter_thread.started.connect(self._filter_worker.run)
        self._filter_worker.finished.connect(
            lambda keep: self._on_contrast_filter_done(keep, n_total, source, min_ratio, ring_radius)
        )
        self._filter_worker.finished.connect(self._filter_thread.quit)
        self._filter_thread.start()

    def _on_contrast_filter_done(
        self, keep: set, n_total: int, source: str,
        min_ratio: float, ring_radius: int
    ):
        self.btn_apply_contrast.setEnabled(True)
        self.progress.setVisible(False)

        if self._masks_raw is None:
            return

        masks = self._masks_raw
        max_id = int(masks.max())
        lut = np.zeros(max_id + 1, dtype=masks.dtype)
        for rid in keep:
            if rid <= max_id:
                lut[rid] = rid
        filtered = lut[masks]

        self._masks_for_count = filtered
        self.chk_intensity_filter.setChecked(True)

        n_kept = len(keep)
        n_removed = n_total - n_kept
        self.lbl_contrast_result.setText(
            f"Kept {n_kept} / {n_total} instances  (removed {n_removed})\n"
            f"ratio={min_ratio:.2f}, ring={ring_radius}px, src={source}"
        )
        self.info.append(
            f"Local contrast filter: {n_kept}/{n_total} kept "
            f"(ratio≥{min_ratio:.2f}, ring={ring_radius}px, intensity from {source})"
        )

        name = "PVcount Masks (contrast-filtered)"
        out = filtered.astype(np.uint16) if filtered.max() <= 65535 else filtered
        if name in self.viewer.layers:
            self.viewer.layers[name].data = out
        else:
            self.viewer.add_labels(out, name=name, opacity=0.5)

    def _run_count(self):
        masks_path = Path(self.le_masks.text().strip()) if self.le_masks.text().strip() else None
        overlay_path = Path(self.le_overlay.text().strip()) if self.le_overlay.text().strip() else None
        if not masks_path or not masks_path.exists():
            QMessageBox.warning(self, "Masks", "Select an existing masks (.npy) file.")
            return
        if not overlay_path or not overlay_path.exists():
            QMessageBox.warning(self, "Overlay", "Select an existing overlay (.npz) file.")
            return

        self.btn_run.setEnabled(False)
        self.progress.setVisible(True)
        self._last_overlay_for_counts = str(overlay_path)

        ont_path = self.le_ontology.text().strip()
        use_filtered = self.chk_intensity_filter.isChecked() and getattr(self, "_masks_for_count", None) is not None
        masks_array = self._masks_for_count if use_filtered else None
        self._worker = _CountWorker(
            masks_path, overlay_path,
            ontology_path=Path(ont_path) if ont_path else None,
            masks_array=masks_array,
        )
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_count_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

    def _on_count_finished(self, counts: dict, vols: dict, ontology: Optional[dict],
                           error_msg: Optional[str], is_binary: bool = False,
                           npz_region_ids: Optional[list] = None,
                           per_cell_rows: Optional[list] = None):
        self.progress.setVisible(False)
        self.btn_run.setEnabled(True)

        if error_msg:
            self.info.setPlainText(f"Error: {error_msg}")
            QMessageBox.critical(self, "Count error", error_msg)
            return

        self._counts = dict(counts)
        self._vols = dict(vols)
        self._per_cell_data = per_cell_rows or []
        self._is_binary_overlay = is_binary
        self._npz_region_ids = npz_region_ids
        # Use ontology from worker; fallback to app-loaded atlas ontology (CCF at startup)
        self._ontology = ontology if ontology else getattr(self.state.atlas, "ontology", None) or {}

        # Sync to state for Napari cursor display (PVcount Overlay)
        self.state.pvcount_counts = dict(self._counts)

        # Order: NPZ region_ids when present, then sort by count (desc)
        order_ids = npz_region_ids if npz_region_ids else sorted(self._counts.keys())
        order_ids = sorted(order_ids, key=lambda rid: self._counts.get(rid, 0), reverse=True)
        total_cells = sum(self._counts.values())
        n_with_cells = sum(1 for rid in order_ids if self._counts.get(rid, 0) > 0)
        n_zero = len(order_ids) - n_with_cells
        self.info.setPlainText(
            f"Counted {total_cells} cells in {len(order_ids)} regions "
            f"({n_with_cells} with cells, {n_zero} with 0). "
            f"Per-cell data: {len(self._per_cell_data)} cells. "
            f"Edit count column and Export CSV."
        )

        # ND2-derived voxel size for physical volumes (mm^3)
        voxel_vol_mm3 = None
        try:
            px = (self.state.input_meta or {}).get("pixel_size_um") or {}
            x_um = float(px.get("x")) if px.get("x") is not None else None
            y_um = float(px.get("y")) if px.get("y") is not None else None
            z_um = (self.state.input_meta or {}).get("z_step_um")
            z_um = float(z_um) if z_um is not None else (float(px.get("z")) if px.get("z") is not None else None)
            if x_um and y_um and z_um:
                voxel_vol_mm3 = (x_um * y_um * z_um) / 1e9
        except Exception:
            voxel_vol_mm3 = None

        # Per-region aggregates from per-cell data
        has_intensity = any(r.get("mean_intensity") != "" for r in self._per_cell_data)
        per_region_cell_sizes: dict = {}
        per_region_cell_intensity: dict = {}
        for r in self._per_cell_data:
            rid = r["region_id"]
            per_region_cell_sizes.setdefault(rid, []).append(r["size_voxels"])
            if has_intensity and r["mean_intensity"] != "":
                per_region_cell_intensity.setdefault(rid, []).append(float(r["mean_intensity"]))

        # Populate summary table
        include_vols = bool(self._vols)
        include_percell = bool(self._per_cell_data)
        self.table_counts.blockSignals(True)
        try:
            headers = ["region_id", "acronym", "name", "count"]
            if include_vols:
                headers += ["volume_voxels", "volume_mm3", "cells_per_mm3"]
            if include_percell:
                headers.append("mean_cell_size_voxels")
                if has_intensity:
                    headers.append("mean_cell_intensity")
            self.table_counts.setColumnCount(len(headers))
            self.table_counts.setHorizontalHeaderLabels(headers)
            self.table_counts.setRowCount(len(order_ids))

            col_vol   = headers.index("volume_voxels")    if "volume_voxels"    in headers else -1
            col_volmm = headers.index("volume_mm3")       if "volume_mm3"       in headers else -1
            col_dens  = headers.index("cells_per_mm3")    if "cells_per_mm3"    in headers else -1
            col_csz   = headers.index("mean_cell_size_voxels") if "mean_cell_size_voxels" in headers else -1
            col_cint  = headers.index("mean_cell_intensity")   if "mean_cell_intensity"   in headers else -1

            for row, rid in enumerate(order_ids):
                self.table_counts.setItem(row, 0, QTableWidgetItem(str(rid)))
                self.table_counts.setItem(row, 1, QTableWidgetItem(""))
                self.table_counts.setItem(row, 2, QTableWidgetItem(""))
                count_val = int(self._counts.get(rid, 0))
                self.table_counts.setItem(row, 3, QTableWidgetItem(str(count_val)))

                if col_vol >= 0:
                    vol = int(self._vols.get(rid, 0) or 0)
                    self.table_counts.setItem(row, col_vol, QTableWidgetItem(str(vol)))
                    if voxel_vol_mm3 is not None and vol > 0:
                        vol_mm3 = vol * voxel_vol_mm3
                        self.table_counts.setItem(row, col_volmm, QTableWidgetItem(f"{vol_mm3:.6f}"))
                        dens = count_val / vol_mm3 if vol_mm3 > 0 else 0.0
                        self.table_counts.setItem(row, col_dens, QTableWidgetItem(f"{dens:.3f}"))
                    else:
                        self.table_counts.setItem(row, col_volmm, QTableWidgetItem(""))
                        self.table_counts.setItem(row, col_dens, QTableWidgetItem(""))

                if col_csz >= 0:
                    sizes = per_region_cell_sizes.get(rid, [])
                    mean_sz = f"{np.mean(sizes):.1f}" if sizes else ""
                    self.table_counts.setItem(row, col_csz, QTableWidgetItem(mean_sz))

                if col_cint >= 0:
                    ints = per_region_cell_intensity.get(rid, [])
                    mean_in = f"{np.mean(ints):.1f}" if ints else ""
                    self.table_counts.setItem(row, col_cint, QTableWidgetItem(mean_in))

                # Fill acronym/name from ontology
                if self._ontology and int(rid) in self._ontology:
                    info = self._ontology[int(rid)]
                    self.table_counts.item(row, 1).setText(info.get("acronym", "???"))
                    self.table_counts.item(row, 2).setText(info.get("name", f"ID:{rid}"))
                elif is_binary and rid == 1 and len(order_ids) == 1:
                    self.table_counts.item(row, 1).setText("Combined")
                    self.table_counts.item(row, 2).setText("Combined region (binary overlay)")

                # Only count column (3) editable; others read-only
                for col in range(self.table_counts.columnCount()):
                    item = self.table_counts.item(row, col)
                    if item and col != 3:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        finally:
            self.table_counts.blockSignals(False)
        self.btn_export.setEnabled(True)
        self.btn_export_percell.setEnabled(bool(self._per_cell_data))

        # Auto-save counts CSV
        overlay_txt = getattr(self, "_last_overlay_for_counts", "") or self.le_overlay.text().strip()
        if overlay_txt:
            try:
                ov = Path(overlay_txt)
                auto_path = ov.parent / f"{ov.stem}_counts.csv"
                self._write_counts_csv(auto_path)
                self.info.append(f"\nAuto-saved counts CSV: {auto_path}")
                # Auto-save per-cell CSV alongside
                if self._per_cell_data:
                    pc_path = ov.parent / f"{ov.stem}_percell.csv"
                    self._write_per_cell_csv(pc_path)
                    self.info.append(f"Auto-saved per-cell CSV: {pc_path}")
            except Exception as e:
                self.info.append(f"\nAuto-save failed: {e}")

    def _on_table_cell_changed(self, row: int, col: int):
        """Sync edited count from table to _counts and state.pvcount_counts."""
        if col != 3 or row < 0 or row >= self.table_counts.rowCount():
            return
        rid_item = self.table_counts.item(row, 0)
        count_item = self.table_counts.item(row, 3)
        if not rid_item or not count_item:
            return
        try:
            rid = int(rid_item.text())
            count = int(count_item.text())
        except (ValueError, TypeError):
            return
        self._counts[rid] = count
        if self.state.pvcount_counts is not None:
            self.state.pvcount_counts[rid] = count
        self.info.append(f"  region_id={rid} count set to {count}")

    def _write_counts_csv(self, path: Path) -> None:
        """Write current table_counts to CSV at path (all columns)."""
        nc = self.table_counts.columnCount()
        header = []
        for col in range(nc):
            h = self.table_counts.horizontalHeaderItem(col)
            header.append(h.text() if h else f"col{col}")
        rows = [header]
        for row in range(self.table_counts.rowCount()):
            row_data = []
            for col in range(nc):
                item = self.table_counts.item(row, col)
                row_data.append(item.text() if item else "")
            rows.append(row_data)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(rows)

    def _write_per_cell_csv(self, path: Path) -> None:
        """Write per-cell stats to CSV."""
        if not self._per_cell_data:
            return
        # Build header from first row's keys (ordered)
        header = ["cell_id", "region_id", "region_acronym", "region_name",
                  "size_voxels", "mean_intensity", "centroid_z", "centroid_y", "centroid_x"]
        rows = [header]
        ont = getattr(self, "_ontology", {}) or {}
        for r in self._per_cell_data:
            rid = r["region_id"]
            info = ont.get(rid, {})
            rows.append([
                r["cell_id"],
                rid,
                info.get("acronym", ""),
                info.get("name", ""),
                r["size_voxels"],
                r["mean_intensity"],
                r["centroid_z"],
                r["centroid_y"],
                r["centroid_x"],
            ])
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(rows)

    def _export_csv(self):
        if self.table_counts.rowCount() == 0:
            QMessageBox.warning(self, "Export", "Run count first.")
            return

        default = ""
        if self.le_overlay.text().strip():
            ov = Path(self.le_overlay.text().strip())
            default = str(ov.parent / f"{ov.stem}_counts.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Summary CSV", default, "CSV (*.csv);;All (*)")
        if not path:
            return

        self._write_counts_csv(Path(path))
        self.info.append(f"\nWrote: {path}")
        QMessageBox.information(self, "Export", f"Saved: {path}")

    def _export_per_cell_csv(self):
        if not getattr(self, "_per_cell_data", None):
            QMessageBox.warning(self, "Export", "Run count first (no per-cell data).")
            return

        default = ""
        if self.le_overlay.text().strip():
            ov = Path(self.le_overlay.text().strip())
            default = str(ov.parent / f"{ov.stem}_percell.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Per-cell CSV", default, "CSV (*.csv);;All (*)")
        if not path:
            return

        self._write_per_cell_csv(Path(path))
        self.info.append(f"\nWrote per-cell CSV: {path}")
        QMessageBox.information(self, "Export", f"Saved: {path}")

    def activate(self):
        """When tab is shown, suggest masks and overlay paths from Input image path if fields are empty."""
        if not _PVCOUNT_AVAILABLE:
            return
        if not self.state.input_path:
            return
        if not self.le_masks.text().strip():
            suggested_masks = _default_masks_path(self.state)
            if suggested_masks and Path(suggested_masks).exists():
                self.le_masks.setText(suggested_masks)
        if not self.le_overlay.text().strip():
            suggested = _default_overlay_path(self.state)
            if suggested and Path(suggested).exists():
                self.le_overlay.setText(suggested)

    def deactivate(self):
        pass
