"""
Tab 5 — 2D overlap detection  +  3D region extraction → Input overlay.

Workflow
--------
1. Compute 2D overlap between selected brain regions and Input mask.
2. Extract the selected region from the 3D volume (Tab 4) and map it
   onto the Input Z-stack (treated as a full 3D volume).
   - Volume Z → Input Z via linear mapping using absolute Z metadata.
   - Region mask is cropped to the Input footprint in composite space.
3. Display "Input 3D" and "Region Mask 3D" as napari layers.
4. Optionally export as NPZ.

NPZ export (overlay.npz)
-----------------------
- region_mask_3d uses CCF structure IDs (same as Atlas ontology), int32.
- By default: region_mask_3d is binary 0/1 (uint8), single combined region.
- If "Save per-region labels" is checked and multiple regions selected:
  region_mask_3d is int32 with atlas structure ID per voxel; region_ids
  lists the IDs that appear in the mask. Use with pvcount for per-region counts.
- input_3d (Input intensity) enables Tab 6 PVcount to report slice-overlap volume
  (region voxels with non-zero signal) and density in that volume.
"""

import numpy as np
import cv2
from pathlib import Path
from scipy.ndimage import shift as ndi_shift
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QTextEdit, QFileDialog, QProgressBar,
    QDoubleSpinBox, QSpinBox, QCheckBox, QComboBox, QMessageBox,
)
from qtpy.QtCore import QCoreApplication
import napari

from typing import Optional, Tuple

from ..models.project_state import ProjectState


class Tab5Overlap(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._build_ui()
        state.regions_changed.connect(self._on_regions_changed)
        state.volume_stale_changed.connect(self._update_guard_labels)

    # =========== UI =====================================================
    def _build_ui(self):
        root = QVBoxLayout(self)

        self.lbl_guard = QLabel("")
        self.lbl_guard.setStyleSheet("color: red; font-weight: bold;")
        self.lbl_guard.setWordWrap(True)
        self.lbl_guard.hide()
        root.addWidget(self.lbl_guard)

        # --- 2D overlap (original) ---
        g1 = QGroupBox("2D Overlap")
        gl1 = QVBoxLayout(g1)
        btn = QPushButton("Compute Overlap")
        btn.clicked.connect(self._compute_overlap)
        gl1.addWidget(btn)
        self.lbl = QLabel("Select regions in Tab 3 first.")
        self.lbl.setWordWrap(True)
        gl1.addWidget(self.lbl)
        root.addWidget(g1)

        # --- 3D extraction (new) ---
        g2 = QGroupBox("3D Region → Input Overlay")
        gl2 = QVBoxLayout(g2)
        btn3d = QPushButton("Extract Region → Input Overlay")
        btn3d.clicked.connect(self._extract_region_to_input)
        gl2.addWidget(btn3d)
        self.progress = QProgressBar()
        gl2.addWidget(self.progress)
        # Smooth mask edges (per-slice 2D)
        row_smooth = QHBoxLayout()
        row_smooth.addWidget(QLabel("Smooth:"))
        self.combo_smooth = QComboBox()
        self.combo_smooth.addItems(["None", "Gaussian", "Convex hull"])
        self.combo_smooth.setToolTip(
            "None: no smoothing. Gaussian: blur + threshold. Convex hull: per-slice convex hull."
        )
        row_smooth.addWidget(self.combo_smooth)
        row_smooth.addWidget(QLabel("Sigma (px):"))
        self.sb_smooth_sigma = QDoubleSpinBox()
        self.sb_smooth_sigma.setRange(0.5, 5.0)
        self.sb_smooth_sigma.setValue(1.0)
        self.sb_smooth_sigma.setDecimals(1)
        self.sb_smooth_sigma.setSingleStep(0.5)
        self.sb_smooth_sigma.setToolTip("Gaussian sigma (used when Smooth=Gaussian).")
        row_smooth.addWidget(self.sb_smooth_sigma)
        gl2.addLayout(row_smooth)

        # XY offset for Region Mask 3D (subpixel)
        row_off = QHBoxLayout()
        row_off.addWidget(QLabel("Mask offset X:"))
        self.sb_offset_x = QDoubleSpinBox()
        self.sb_offset_x.setRange(-500, 500)
        self.sb_offset_x.setValue(0)
        self.sb_offset_x.setDecimals(1)
        self.sb_offset_x.setSingleStep(0.5)
        self.sb_offset_x.setToolTip("Shift Region Mask 3D in X (positive = right, subpixel).")
        row_off.addWidget(self.sb_offset_x)
        row_off.addWidget(QLabel("Y:"))
        self.sb_offset_y = QDoubleSpinBox()
        self.sb_offset_y.setRange(-500, 500)
        self.sb_offset_y.setValue(0)
        self.sb_offset_y.setDecimals(1)
        self.sb_offset_y.setSingleStep(0.5)
        self.sb_offset_y.setToolTip("Shift Region Mask 3D in Y (positive = down, subpixel).")
        row_off.addWidget(self.sb_offset_y)
        gl2.addLayout(row_off)
        # Z offset
        row_off_z = QHBoxLayout()
        row_off_z.addWidget(QLabel("Mask offset Z:"))
        self.sb_offset_z = QSpinBox()
        self.sb_offset_z.setRange(-50, 50)
        self.sb_offset_z.setValue(0)
        self.sb_offset_z.setToolTip("Shift Region Mask 3D in Z (slices).")
        row_off_z.addWidget(self.sb_offset_z)
        gl2.addLayout(row_off_z)
        self.sb_offset_x.valueChanged.connect(self._on_mask_offset_changed)
        self.sb_offset_y.valueChanged.connect(self._on_mask_offset_changed)
        self.sb_offset_z.valueChanged.connect(self._on_mask_offset_changed)
        root.addWidget(g2)

        # --- Export ---
        g3 = QGroupBox("Export")
        gl3 = QVBoxLayout(g3)
        btn_save = QPushButton("Save 2D Overlap & Cropped")
        btn_save.clicked.connect(self._save_2d)
        gl3.addWidget(btn_save)
        self.cb_multilabel = QCheckBox("Save per-region labels (multi-label NPZ)")
        self.cb_multilabel.setToolTip(
            "If multiple regions selected: save region_mask_3d with atlas region IDs per voxel (for per-region cell count). "
            "If unchecked or single region: save binary 0/1 (single combined region)."
        )
        self.cb_multilabel.setChecked(True)
        gl3.addWidget(self.cb_multilabel)
        btn_save3d = QPushButton("Save 3D as NPZ")
        btn_save3d.clicked.connect(self._save_3d)
        gl3.addWidget(btn_save3d)
        btn_save_img = QPushButton("Save Extracted Region Images")
        btn_save_img.setToolTip(
            "Save masked region TIFFs under {input}_extracted/:\n"
            "• After Extract: combined.tif (multipage Z) + per-region .tif\n"
            "• Else after Overlap: combined_cropped.tif\n"
            "Default folder = same directory as Input."
        )
        btn_save_img.clicked.connect(self._save_extracted_images)
        gl3.addWidget(btn_save_img)
        self.lbl_npz_status = QLabel("")
        self.lbl_npz_status.setStyleSheet("color: #c60; font-weight: bold;")
        self.lbl_npz_status.setWordWrap(True)
        gl3.addWidget(self.lbl_npz_status)
        root.addWidget(g3)

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(220)
        root.addWidget(self.info)
        root.addStretch()

    # =========== 2D overlap (unchanged logic) ===========================
    def _compute_overlap(self):
        region_mask = self.state.region_mask
        input_mask = self.state.input_mask

        if region_mask is None:
            self.info.append("No region mask – select regions in Tab 3.")
            return
        if input_mask is None:
            self.info.append("No input mask – create composite in Tab 0.")
            return

        if region_mask.shape != input_mask.shape:
            self.info.append(
                f"Shape mismatch: region {region_mask.shape} vs input {input_mask.shape}")
            return

        overlap = region_mask & input_mask
        self.state.overlap_mask = overlap

        r_area = int(np.sum(region_mask))
        i_area = int(np.sum(input_mask))
        o_area = int(np.sum(overlap))
        pct_r = (o_area / r_area * 100) if r_area else 0
        pct_i = (o_area / i_area * 100) if i_area else 0

        self.info.append(
            f"Region: {r_area:,} px | Input: {i_area:,} px | "
            f"Overlap: {o_area:,} px\n"
            f"  {pct_r:.1f}% of region, {pct_i:.1f}% of input"
        )
        self.lbl.setText(f"Overlap: {o_area:,} pixels")

        # Crop to Input bounding box
        ys, xs = np.where(input_mask)
        if len(ys) > 0:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            if self.state.composite_rgb is not None:
                cropped = self.state.composite_rgb[y0:y1, x0:x1].copy()
                crop_mask = overlap[y0:y1, x0:x1]
                cropped[~crop_mask] = 0
                self.state.cropped_input = cropped
        else:
            self.state.cropped_input = None

        self.state.overlap_changed.emit()
        self._show_2d_layers()

    # =========== 3D extraction ==========================================
    def _extract_region_to_input(self):
        """Map volume annotation → Input Z-stack, crop to Input footprint."""
        if self.state.volume_stale:
            ans = QMessageBox.warning(
                self,
                "Stale volume",
                "The 3D volume may be outdated (affine, markers, or regions changed).\n"
                "Rebuild in Tab 4 before extracting overlay for counting.\n\n"
                "Extract anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        if self.state.volume_z_is_preview:
            ans = QMessageBox.warning(
                self,
                "Preview volume",
                "This volume was built with 3-Slice Preview (Z-interpolated).\n"
                "Absolute µm Z mapping is disabled. Not recommended for publication counts.\n\n"
                "Continue extract?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        vol = self.state.volume_annotation       # (Nz, H, W) int32
        inp = self.state.input_image             # (Z, H, W) uint8
        sel_ids = self.state.selected_region_ids

        if vol is None:
            self.info.append("No 3D volume – run Tab 4 first.")
            return
        if inp is None:
            self.info.append("No Input image – load in Tab 0 first.")
            return
        if not sel_ids:
            self.info.append("No regions selected – pick in Tab 3.")
            return

        nz_vol = vol.shape[0]
        nz_in = inp.shape[0]
        in_h, in_w = inp.shape[1], inp.shape[2]

        # --- Build per-slice Z mapping: input slice iz → volume slice vz ---
        # Prefer absolute µm mapping when metadata and registration anchor are available.
        # Falls back to index-proportional if data is missing.
        #
        # volume_z_start_vox = atlas Z at volume[0]; volume_z_end_vox = atlas Z at volume[-1].
        # These already account for Tab4's "Invert Z" option, so _vz_f is correct for both
        # normal and inverted volumes.
        _z_positions_in = self.state.input_meta.get('z_positions_um')
        _vol_z_start = self.state.volume_z_start_vox
        _vol_z_end   = self.state.volume_z_end_vox
        _vol_z_mid   = self.state.volume_z_mid_vox
        _res_um      = self.state.atlas.resolution_um
        _matched_z_um = self.state.matched_z_um
        _z_ref_um = self.state.z_ref_um if self.state.has_z_metadata else _matched_z_um
        # Guard: absolute Z requires valid metadata, a non-degenerate volume Z range,
        # and that the volume was NOT built as a 3-Slice Preview (interpolated, not true Z).
        _use_abs_z = (
            _z_positions_in is not None
            and len(_z_positions_in) == nz_in
            and self.state.has_z_metadata
            and _vol_z_start != _vol_z_end
            and nz_vol > 1
            and _res_um > 0.0
            and not self.state.volume_z_is_preview
        )

        def _vz_f(iz: int) -> float:
            if _use_abs_z:
                delta_vox = (_z_positions_in[iz] - _z_ref_um) / _res_um
                atlas_z = _vol_z_mid + delta_vox
                # Linear map: atlas_z → volume index using actual start/end Z
                return (atlas_z - _vol_z_start) / (_vol_z_end - _vol_z_start) * (nz_vol - 1)
            return iz * (nz_vol - 1) / (nz_in - 1) if nz_in > 1 else 0.0

        if _use_abs_z:
            inv_note = " [inverted]" if _vol_z_start > _vol_z_end else ""
            self.info.append(
                f"Z mapping: absolute µm{inv_note} (matched={_matched_z_um:.1f} µm, "
                f"ref={_z_ref_um:.1f} µm, "
                f"vol[0]={_vol_z_start:.0f}→vol[-1]={_vol_z_end:.0f} vox @ {_res_um:.0f} µm/vox)"
            )
        else:
            reason = "3-slice preview" if self.state.volume_z_is_preview else "no absolute Z metadata"
            self.info.append(f"Z mapping: index-proportional ({reason})")

        # --- Fast path: volume XYZ matches input shape exactly ---
        # Still applies _vz_f for Z to handle invert_z correctly.
        if vol.shape == inp.shape:
            out_input = np.array(inp, dtype=np.uint8)
            out_mask = np.zeros((nz_in, in_h, in_w), dtype=np.uint8)
            out_mask_ids = np.zeros((nz_in, in_h, in_w), dtype=np.uint32)
            for iz in range(nz_in):
                vz = max(0, min(nz_vol - 1, int(round(_vz_f(iz)))))
                for rid in sel_ids:
                    out_mask[iz][vol[vz] == rid] = 1
                out_mask_ids[iz] = np.where(
                    np.isin(vol[vz], sel_ids), vol[vz].astype(np.uint32), 0
                )
            self.info.append(
                f"Volume matches input shape {vol.shape} — direct overlay (Z via _vz_f)"
            )
        else:
            # Volume XY may already be at input resolution (Tab 4 match_input)
            # or at composite resolution. Only apply composite-space XY crop
            # when volume is NOT already input-sized.
            vol_matches_input_xy = (vol.shape[1] == in_h and vol.shape[2] == in_w)

            if vol_matches_input_xy:
                # XY already matches input — only Z mapping needed
                self.info.append(
                    f"Volume XY matches Input ({in_h}×{in_w}), Z mapping only: "
                    f"{nz_vol} vol → {nz_in} input slices"
                )
                out_input = np.array(inp, dtype=np.uint8)
                out_mask = np.zeros((nz_in, in_h, in_w), dtype=np.uint8)
                out_mask_ids = np.zeros((nz_in, in_h, in_w), dtype=np.uint32)

                self.progress.setMaximum(nz_in)
                self.progress.setValue(0)
                for iz in range(nz_in):
                    self.progress.setValue(iz)
                    QCoreApplication.processEvents()
                    if nz_vol > 1:
                        vz_f = _vz_f(iz)
                    else:
                        vz_f = 0.0
                    vz = max(0, min(nz_vol - 1, int(round(vz_f))))
                    vol_slice = vol[vz]
                    for rid in sel_ids:
                        out_mask[iz][vol_slice == rid] = 1
                    out_mask_ids[iz] = np.where(
                        np.isin(vol_slice, sel_ids),
                        vol_slice.astype(np.uint32), 0,
                    )
                self.progress.setValue(nz_in)
            else:
                # Volume is composite-resolution — crop to Input footprint
                off_row, off_col = self.state.input_offset_px
                scale = self.state.input_scale

                comp_in_h = max(1, int(in_h * scale))
                comp_in_w = max(1, int(in_w * scale))

                r0 = int(round(off_row))
                c0 = int(round(off_col))
                comp_h, comp_w = vol.shape[1], vol.shape[2]

                cr0 = max(0, r0)
                cc0 = max(0, c0)
                cr1 = min(comp_h, r0 + comp_in_h)
                cc1 = min(comp_w, c0 + comp_in_w)
                crop_h = cr1 - cr0
                crop_w = cc1 - cc0

                if crop_h <= 0 or crop_w <= 0:
                    self.info.append("Input footprint does not overlap composite region.")
                    return

                self.info.append(
                    f"Volume {vol.shape} → Input {inp.shape}\n"
                    f"  Input footprint in composite: rows [{cr0}:{cr1}], cols [{cc0}:{cc1}]\n"
                    f"  scale={scale:.4f}, offset=({r0},{c0})"
                )

                out_input = np.zeros((nz_in, crop_h, crop_w), dtype=np.uint8)
                out_mask = np.zeros((nz_in, crop_h, crop_w), dtype=np.uint8)
                out_mask_ids = np.zeros((nz_in, crop_h, crop_w), dtype=np.uint32)

                self.progress.setMaximum(nz_in)
                self.progress.setValue(0)

                for iz in range(nz_in):
                    self.progress.setValue(iz)
                    QCoreApplication.processEvents()

                    if nz_vol > 1:
                        vz_f = _vz_f(iz)
                    else:
                        vz_f = 0.0
                    vz = max(0, min(nz_vol - 1, int(round(vz_f))))

                    vol_slice = vol[vz]

                    region_slice = np.zeros(vol_slice.shape, dtype=np.uint8)
                    for rid in sel_ids:
                        region_slice[vol_slice == rid] = 1

                    out_mask[iz] = region_slice[cr0:cr1, cc0:cc1]

                    ids_slice = np.where(
                        np.isin(vol_slice, sel_ids),
                        vol_slice.astype(np.uint32), 0,
                    )
                    out_mask_ids[iz] = ids_slice[cr0:cr1, cc0:cc1]

                    out_input[iz] = cv2.resize(
                        inp[iz], (crop_w, crop_h), interpolation=cv2.INTER_LINEAR
                    ) if (inp[iz].shape[0] != crop_h or inp[iz].shape[1] != crop_w) else inp[iz]

                self.progress.setValue(nz_in)

        # --- Optional per-slice smoothing ---
        smooth_method = getattr(self, "combo_smooth", None)
        if smooth_method is not None and smooth_method.currentText() != "None":
            method = smooth_method.currentText().lower().replace(" ", "_")
            sigma = float(self.sb_smooth_sigma.value())
            out_mask, out_mask_ids = self._smooth_mask_3d(
                out_mask, out_mask_ids, method=method, sigma=sigma
            )
            self.info.append(f"Mask smoothed: {smooth_method.currentText()}.")

        # Store for export
        self._out_input = out_input
        self._out_mask = out_mask
        self._out_mask_ids = out_mask_ids
        self._out_sel_ids = list(sel_ids)

        n_pos = int(np.sum(out_mask > 0))
        self.info.append(
            f"Done. Region mask voxels: {n_pos:,} / {out_mask.size:,}\n"
            f"Output shape: {out_input.shape}"
        )

        # --- Show in napari --------------------------------------------
        if "Input 3D" in self.viewer.layers:
            self.viewer.layers["Input 3D"].data = out_input
        else:
            self.viewer.add_image(out_input, name="Input 3D", colormap="gray")

        self._out_mask_raw = out_mask  # keep unshifted for re-applying offset
        self._out_mask_ids_raw = out_mask_ids  # keep unshifted IDs for hover/export
        mask_display = self._apply_mask_offset(out_mask)
        if "Region Mask 3D" in self.viewer.layers:
            self.viewer.layers["Region Mask 3D"].data = mask_display.astype(np.int32)
        else:
            self.viewer.add_labels(mask_display.astype(np.int32),
                                    name="Region Mask 3D", opacity=0.45)

        # IDs layer (for hover → region name). Only meaningful when multi-label data exists.
        if out_mask_ids is not None:
            ids_display = self._apply_mask_offset(out_mask_ids).astype(np.int32)
            if "Region IDs 3D" in self.viewer.layers:
                self.viewer.layers["Region IDs 3D"].data = ids_display
            else:
                self.viewer.add_labels(
                    ids_display, name="Region IDs 3D", opacity=0.55,
                    metadata={"is_region_id_layer": True},
                )

            # Sanity check: IDs in mask should be a subset of selected region IDs.
            uniq = np.unique(ids_display)
            ids_in_mask = sorted(int(x) for x in uniq if x > 0)
            extra = sorted(set(ids_in_mask) - set(int(x) for x in sel_ids))
            if extra:
                self.info.append(f"⚠️ IDs in mask not in selection: {extra[:20]}{'...' if len(extra) > 20 else ''}")
            else:
                self.info.append(f"IDs in mask: {len(ids_in_mask)} (subset of selection)")

        # Workflow: auto-save overlay NPZ to default path so Tab 6 can use it without manual save
        saved_path = self._save_3d_to_default_path()
        if saved_path:
            self.info.append(f"Auto-saved overlay: {saved_path}")
            self._update_npz_status_label()

    def _update_npz_status_label(self):
        if self.state.overlay_npz_stale:
            self.lbl_npz_status.setText(
                "Overlay NPZ on disk is OUT OF DATE (offsets changed). Save 3D as NPZ before Tab 6."
            )
            self.lbl_npz_status.show()
        else:
            self.lbl_npz_status.hide()

    def _update_guard_labels(self):
        if self.state.volume_stale and self.state.volume_annotation is not None:
            self.lbl_guard.setText(
                "Warning: 3D volume may be stale — rebuild Tab 4 before extract."
            )
            self.lbl_guard.show()
        elif not self.state.selected_region_ids or self.state.volume_annotation is None:
            missing = []
            if self.state.volume_annotation is None:
                missing.append("3D Volume (Tab 4)")
            if not self.state.selected_region_ids:
                missing.append("Region selection (Tab 3)")
            if missing:
                self.lbl_guard.setText("Prerequisites: " + ", ".join(missing))
                self.lbl_guard.show()
            else:
                self.lbl_guard.hide()
        else:
            self.lbl_guard.hide()

    def _smooth_mask_3d(
        self,
        mask_binary: np.ndarray,
        mask_ids: Optional[np.ndarray],
        method: str = "gaussian",
        sigma: float = 1.0,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Smooth binary (and optionally multi-label) 3D mask per-slice.
        method: "gaussian" (blur+threshold) or "convex_hull" (per-slice convex hull).
        """
        out_bin = np.zeros_like(mask_binary, dtype=np.uint8)
        out_ids = np.zeros_like(mask_ids, dtype=mask_ids.dtype) if mask_ids is not None else None

        if method == "convex_hull":
            for z in range(mask_binary.shape[0]):
                out_bin[z], out_ids_z = self._smooth_slice_convex_hull(
                    mask_binary[z],
                    mask_ids[z] if mask_ids is not None else None,
                )
                if out_ids is not None and out_ids_z is not None:
                    out_ids[z] = out_ids_z
        else:
            # gaussian
            k = max(3, int(round(sigma * 4)) | 1)
            for z in range(mask_binary.shape[0]):
                sl = mask_binary[z].astype(np.float32)
                blurred = cv2.GaussianBlur(sl, (k, k), sigma)
                out_bin[z] = (blurred > 0.5).astype(np.uint8)
                if mask_ids is not None and out_ids is not None:
                    out_ids[z] = np.where(out_bin[z], mask_ids[z], 0)
        return out_bin, out_ids

    def _smooth_slice_convex_hull(
        self,
        mask_slice: np.ndarray,
        ids_slice: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Per-slice convex hull. Handles binary and multi-label."""
        out_bin = np.zeros_like(mask_slice, dtype=np.uint8)
        out_ids = np.zeros_like(ids_slice, dtype=ids_slice.dtype) if ids_slice is not None else None

        if ids_slice is not None:
            # Multi-label: convex hull per region ID
            for rid in np.unique(ids_slice):
                if rid == 0:
                    continue
                binary = (ids_slice == rid).astype(np.uint8)
                hull_mask = self._convex_hull_2d(binary)
                out_bin[hull_mask > 0] = 1
                out_ids[hull_mask > 0] = rid
        else:
            # Binary
            out_bin = self._convex_hull_2d(mask_slice.astype(np.uint8))
        return out_bin, out_ids

    def _convex_hull_2d(self, binary: np.ndarray) -> np.ndarray:
        """Fill convex hull of binary mask. Returns uint8 0/1."""
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        out = np.zeros_like(binary, dtype=np.uint8)
        for cnt in contours:
            if len(cnt) < 3:
                continue
            hull = cv2.convexHull(cnt)
            cv2.fillConvexPoly(out, hull, 1)
        return out

    def _apply_mask_offset(self, mask: np.ndarray) -> np.ndarray:
        """Shift mask by (offset_x, offset_y) in XY (subpixel) and offset_z in Z."""
        ox = self.sb_offset_x.value()
        oy = self.sb_offset_y.value()
        oz = int(self.sb_offset_z.value())

        out = mask.copy()
        # Z offset (integer roll)
        if oz != 0:
            out = np.roll(out, oz, axis=0)
            if oz > 0:
                out[:oz] = 0
            else:
                out[oz:] = 0

        if ox == 0.0 and oy == 0.0:
            return out.copy()

        _, H, W = out.shape
        ox_i, oy_i = int(round(ox)), int(round(oy))
        # Fast path: integer offset
        if abs(ox - ox_i) < 1e-6 and abs(oy - oy_i) < 1e-6:
            result = np.zeros_like(out)
            dr_start = max(0, oy_i)
            dr_end = min(H, H + oy_i)
            dc_start = max(0, ox_i)
            dc_end = min(W, W + ox_i)
            if dr_end <= dr_start or dc_end <= dc_start:
                return result
            sr_start = dr_start - oy_i
            sr_end = dr_end - oy_i
            sc_start = dc_start - ox_i
            sc_end = dc_end - ox_i
            result[:, dr_start:dr_end, dc_start:dc_end] = out[:, sr_start:sr_end, sc_start:sc_end]
            return result
        # Sub-pixel shift
        if np.issubdtype(out.dtype, np.integer):
            # Label maps MUST use nearest-neighbor (order=0) — linear
            # interpolation between region IDs creates phantom IDs that
            # corrupt cell-to-region assignment.
            # ndi_shift with order=0 natively supports int/uint dtypes.
            shifted = ndi_shift(out, (0, oy, ox),
                                mode="constant", cval=0, order=0)
            return shifted
        shifted = ndi_shift(
            out.astype(np.float32), (0, oy, ox),
            mode="constant", cval=0.0, order=1
        )
        return shifted.astype(mask.dtype)

    def _on_mask_offset_changed(self):
        """Refresh mask layers when offset spinboxes change."""
        if not hasattr(self, "_out_mask_raw") or self._out_mask_raw is None:
            return
        self.state.mark_overlay_npz_stale()
        self._update_npz_status_label()
        if "Region Mask 3D" not in self.viewer.layers:
            return
        mask_display = self._apply_mask_offset(self._out_mask_raw)
        self.viewer.layers["Region Mask 3D"].data = mask_display.astype(np.int32)
        if hasattr(self, "_out_mask_ids_raw") and self._out_mask_ids_raw is not None:
            if "Region IDs 3D" in self.viewer.layers:
                ids_display = self._apply_mask_offset(self._out_mask_ids_raw)
                self.viewer.layers["Region IDs 3D"].data = ids_display.astype(np.int32)

    # =========== Layer helpers ==========================================
    def _on_regions_changed(self):
        self.lbl.setText(
            f"Selected: {len(self.state.selected_region_ids)} regions "
            f"→ click Compute Overlap")

    def _show_2d_layers(self):
        if self.state.overlap_mask is not None:
            if "Overlap" in self.viewer.layers:
                self.viewer.layers["Overlap"].data = \
                    self.state.overlap_mask.astype(np.int32)
            else:
                self.viewer.add_labels(
                    self.state.overlap_mask.astype(np.int32),
                    name="Overlap", opacity=0.5)
        if self.state.cropped_input is not None:
            if "Cropped" in self.viewer.layers:
                self.viewer.layers["Cropped"].data = self.state.cropped_input
            else:
                self.viewer.add_image(
                    self.state.cropped_input, name="Cropped",
                    rgb=True, visible=True)

    # =========== Export =================================================
    def _default_save_dir(self) -> str:
        """Default save directory: same as input image."""
        if self.state.input_path:
            return str(Path(self.state.input_path).parent)
        return ""

    def _input_stem(self) -> str:
        """Input filename without extension (for default filenames)."""
        return Path(self.state.input_path).stem if self.state.input_path else "output"

    def _save_2d(self):
        start_dir = self._default_save_dir()
        folder = QFileDialog.getExistingDirectory(self, "Save Directory", start_dir)
        if not folder:
            return
        p = Path(folder)
        stem = self._input_stem()
        if self.state.overlap_mask is not None:
            name = f"{stem}_overlap_mask.png"
            cv2.imwrite(str(p / name), self.state.overlap_mask.astype(np.uint8) * 255)
            self.info.append(f"Saved {name}")
        if self.state.cropped_input is not None:
            name = f"{stem}_cropped_overlap.png"
            cv2.imwrite(str(p / name),
                        cv2.cvtColor(self.state.cropped_input, cv2.COLOR_RGB2BGR))
            self.info.append(f"Saved {name}")
        if self.state.input_mask is not None:
            name = f"{stem}_input_mask.png"
            cv2.imwrite(str(p / name), self.state.input_mask.astype(np.uint8) * 255)
            self.info.append(f"Saved {name}")

    def _default_overlay_npz_path(self) -> str:
        """Default path for overlay NPZ: same dir as input, stem_overlay.npz."""
        if not self.state.input_path:
            return ""
        return str(Path(self._default_save_dir()) / f"{self._input_stem()}_overlay.npz")

    def _save_3d_to_default_path(self) -> Optional[str]:
        """Save overlay to default path (no dialog). Returns path if saved, else None."""
        if not hasattr(self, "_out_input") or self._out_input is None:
            return None
        path = self._default_overlay_npz_path()
        if not path:
            return None
        return path if self._write_overlay_npz(path) else None

    def _write_overlay_npz(self, path: str) -> bool:
        """Write current _out_input and mask to NPZ. Returns True on success."""
        if not hasattr(self, "_out_input") or self._out_input is None:
            return False
        use_multilabel = (
            self.cb_multilabel.isChecked()
            and getattr(self, "_out_sel_ids", None) is not None
            and len(self._out_sel_ids) > 1
        )
        if use_multilabel and hasattr(self, "_out_mask_ids") and self._out_mask_ids is not None:
            mask_to_save = self._apply_mask_offset(self._out_mask_ids)
            allowed = set(self._out_sel_ids)
            mask_to_save = np.where(
                np.isin(mask_to_save, list(allowed)),
                mask_to_save.astype(np.int32),
                0,
            )
            unique_in_mask = np.unique(mask_to_save)
            ids_in_mask = sorted(int(x) for x in unique_in_mask if x > 0)
            np.savez_compressed(
                path,
                input_3d=self._out_input,
                region_mask_3d=mask_to_save,
                region_ids=np.array(ids_in_mask, dtype=np.int32),
            )
        else:
            mask_to_save = (
                self._apply_mask_offset(self._out_mask_raw)
                if (hasattr(self, "_out_mask_raw") and self._out_mask_raw is not None)
                else self._out_mask
            )
            mask_to_save = (mask_to_save > 0).astype(np.uint8)
            np.savez_compressed(
                path,
                input_3d=self._out_input,
                region_mask_3d=mask_to_save,
            )
        self.state.clear_overlay_npz_stale(path)
        return True

    def _save_3d(self):
        if not hasattr(self, "_out_input") or self._out_input is None:
            self.info.append("Run Extract Region → Input Overlay first.")
            return
        default = self._default_overlay_npz_path() or ""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save 3D NPZ", default, "NumPy Archive (*.npz)")
        if not path:
            return
        if not self._write_overlay_npz(path):
            return
        self.info.append(f"Saved {path}")
        self._update_npz_status_label()

    def _save_extracted_images(self):
        """Save masked region TIFFs (3D stack preferred, else 2D cropped)."""
        from ..utils.region_export import save_extracted_region_images

        has_3d = hasattr(self, "_out_input") and self._out_input is not None
        has_2d = self.state.cropped_input is not None
        if not has_3d and not has_2d:
            self.info.append(
                "Nothing to save. Run Compute Overlap (2D) or "
                "Extract Region → Input Overlay (3D) first."
            )
            return

        start_dir = self._default_save_dir()
        folder = QFileDialog.getExistingDirectory(
            self, "Save Extracted Region Images (TIFF)", start_dir,
        )
        if not folder:
            return

        stem = self._input_stem()
        atlas = self.state.atlas
        mask_3d = None
        mask_ids = None
        sel_ids = getattr(self, "_out_sel_ids", None) or list(self.state.selected_region_ids)

        if has_3d:
            if hasattr(self, "_out_mask_raw") and self._out_mask_raw is not None:
                mask_3d = self._apply_mask_offset(self._out_mask_raw)
            else:
                mask_3d = self._out_mask
            if hasattr(self, "_out_mask_ids_raw") and self._out_mask_ids_raw is not None:
                mask_ids = self._apply_mask_offset(self._out_mask_ids_raw)
            elif hasattr(self, "_out_mask_ids") and self._out_mask_ids is not None:
                mask_ids = self._out_mask_ids

        written = save_extracted_region_images(
            folder,
            stem,
            input_3d=self._out_input if has_3d else None,
            mask_3d=mask_3d,
            mask_ids_3d=mask_ids,
            region_ids=sel_ids,
            cropped_rgb=None if has_3d else self.state.cropped_input,
            region_acronym_of=atlas.region_acronym,
            region_name_of=atlas.region_name,
        )
        if not written:
            self.info.append("Save failed: no images written.")
            return
        self.info.append(
            f"Saved {len(written)} TIFF(s) under {stem}_extracted/:\n  "
            + "\n  ".join(written[:12])
            + ("\n  …" if len(written) > 12 else "")
        )

    def get_tab_prefs(self) -> dict:
        return {
            "offset_x": self.sb_offset_x.value(),
            "offset_y": self.sb_offset_y.value(),
            "offset_z": self.sb_offset_z.value(),
            "multilabel": self.cb_multilabel.isChecked(),
            "smooth": self.combo_smooth.currentText(),
            "smooth_sigma": self.sb_smooth_sigma.value(),
        }

    def apply_tab_prefs(self, prefs: dict) -> None:
        if not prefs:
            return
        if "offset_x" in prefs:
            self.sb_offset_x.setValue(float(prefs["offset_x"]))
        if "offset_y" in prefs:
            self.sb_offset_y.setValue(float(prefs["offset_y"]))
        if "offset_z" in prefs:
            self.sb_offset_z.setValue(int(prefs["offset_z"]))
        if "multilabel" in prefs:
            self.cb_multilabel.setChecked(bool(prefs["multilabel"]))
        if "smooth" in prefs:
            idx = self.combo_smooth.findText(str(prefs["smooth"]))
            if idx >= 0:
                self.combo_smooth.setCurrentIndex(idx)
        if "smooth_sigma" in prefs:
            self.sb_smooth_sigma.setValue(float(prefs["smooth_sigma"]))

    def _load_overlay_from_npz(self, path: str) -> bool:
        """Load overlay NPZ and set _out_input, masks; update viewer. Returns True on success."""
        path = Path(path)
        if not path.exists():
            return False
        try:
            data = np.load(path, allow_pickle=False)
        except Exception:
            return False
        if "region_mask_3d" not in data or "input_3d" not in data:
            return False
        inp = np.asarray(data["input_3d"])
        rmask = np.asarray(data["region_mask_3d"])
        if inp.shape != rmask.shape:
            return False
        self._out_input = inp.astype(np.uint8)
        # Saved mask may be multilabel (int32) or binary (0/1)
        if rmask.dtype.kind in ("i", "u") and np.unique(rmask).size > 2:
            self._out_mask_ids = rmask.astype(np.int32)
            self._out_mask_ids_raw = rmask.astype(np.int32)
            self._out_mask_raw = (rmask > 0).astype(np.uint8)
            self._out_sel_ids = list(np.unique(rmask[rmask > 0]).astype(int))
        else:
            self._out_mask_raw = (rmask > 0).astype(np.uint8)
            self._out_mask_ids = None
            self._out_mask_ids_raw = None
            self._out_sel_ids = [1]
        # Display with no offset (loaded file is as saved)
        if hasattr(self, "sb_offset_x") and hasattr(self, "sb_offset_y"):
            self.sb_offset_x.setValue(0)
            self.sb_offset_y.setValue(0)
        if "Input 3D" in self.viewer.layers:
            self.viewer.layers["Input 3D"].data = self._out_input
        else:
            self.viewer.add_image(self._out_input, name="Input 3D", colormap="gray")
        if "Region Mask 3D" in self.viewer.layers:
            self.viewer.layers["Region Mask 3D"].data = self._out_mask_raw.astype(np.int32)
        else:
            self.viewer.add_labels(self._out_mask_raw.astype(np.int32), name="Region Mask 3D", opacity=0.45)
        if self._out_mask_ids is not None:
            if "Region IDs 3D" in self.viewer.layers:
                self.viewer.layers["Region IDs 3D"].data = self._out_mask_ids
            else:
                self.viewer.add_labels(
                    self._out_mask_ids, name="Region IDs 3D", opacity=0.55,
                    metadata={"is_region_id_layer": True},
                )
        self.info.append(f"Loaded overlay from {path.name}")
        return True

    # =========== Activate / Deactivate ==================================
    def activate(self):
        self._update_guard_labels()
        self._update_npz_status_label()
        if self.state.composite_rgb is not None:
            if "Composite" not in self.viewer.layers:
                self.viewer.add_image(
                    self.state.composite_rgb, name="Composite", rgb=True)
            self.viewer.layers["Composite"].visible = True
        # If no 3D extract in memory but default overlay file exists, load it so user can proceed to Tab 6
        default_npz = self._default_overlay_npz_path()
        if default_npz and Path(default_npz).exists() and (getattr(self, "_out_input", None) is None):
            self._load_overlay_from_npz(default_npz)
        for name in ["Overlap", "Cropped", "Input 3D", "Region Mask 3D", "Region IDs 3D"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = True
        for name in ["Composite Gray", "Atlas Slice", "Warped Atlas",
                      "Marker Source", "Marker Target", "Annotation",
                      "Region Mask", "Input Mask", "3D Volume"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def deactivate(self):
        for name in ["Overlap", "Cropped", "Input 3D", "Region Mask 3D", "Region IDs 3D"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False
