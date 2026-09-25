"""
Tab 4 — Build 3D brain-region volume from atlas annotation.
"""

import os
import numpy as np
import cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QDoubleSpinBox, QTextEdit, QFileDialog, QProgressBar,
    QCheckBox, QComboBox, QMessageBox,
)
from qtpy.QtCore import QCoreApplication, Qt
from qtpy.QtGui import QCursor
import napari

try:
    import nrrd as nrrd_lib
    NRRD_OK = True
except ImportError:
    NRRD_OK = False

from ..models.project_state import ProjectState, AffineParams
from ..transforms.affine import AffineTransform
from ..transforms.nonlinear import NonlinearTransform
from ..utils.smooth_resize import interpolate_z_linear
from ..utils.markers import sync_markers_from_viewer
from ..utils.volume_build import process_extracted_slice


def _volume_worker_cap(n_slices: int, use_smooth: bool, n_regions: int) -> int:
    """Thread count for post-extract workers (vector smooth is cheap)."""
    cpu = os.cpu_count() or 4
    return min(n_slices, cpu)


class Tab4Volume(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._build_ui()
        state.affine_changed.connect(self._on_registration_changed)
        state.markers_changed.connect(self._on_registration_changed)
        state.regions_changed.connect(self._on_registration_changed)
        state.volume_stale_changed.connect(self._update_stale_label)

    def _build_ui(self):
        root = QVBoxLayout(self)

        self.lbl_guard = QLabel("")
        self.lbl_guard.setStyleSheet("color: red; font-weight: bold;")
        self.lbl_guard.setWordWrap(True)
        self.lbl_guard.hide()
        root.addWidget(self.lbl_guard)

        self.lbl_volume_stale = QLabel("")
        self.lbl_volume_stale.setStyleSheet("color: #c60; font-weight: bold;")
        self.lbl_volume_stale.setWordWrap(True)
        self.lbl_volume_stale.hide()
        root.addWidget(self.lbl_volume_stale)

        g = QGroupBox("Z Planes (atlas voxel Z)")
        gl = QVBoxLayout(g)

        self.lbl_auto = QLabel(
            "(Auto-compute Z planes + interpolation slices from Input metadata)"
        )
        self.lbl_auto.setWordWrap(True)
        gl.addWidget(self.lbl_auto)

        self.sb_z_top = QDoubleSpinBox()
        self.sb_z_top.setRange(0, 1500)
        self.sb_z_top.setValue(180)
        self.sb_z_top.setDecimals(1)
        self.sb_z_top.setSingleStep(1)

        self.sb_z_mid = QDoubleSpinBox()
        self.sb_z_mid.setRange(0, 1500)
        self.sb_z_mid.setValue(220)
        self.sb_z_mid.setDecimals(1)
        self.sb_z_mid.setSingleStep(1)

        self.sb_z_bot = QDoubleSpinBox()
        self.sb_z_bot.setRange(0, 1500)
        self.sb_z_bot.setValue(260)
        self.sb_z_bot.setDecimals(1)
        self.sb_z_bot.setSingleStep(1)

        for label, sb in [("Z top", self.sb_z_top), ("Z target", self.sb_z_mid),
                           ("Z bottom", self.sb_z_bot)]:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(sb)
            gl.addLayout(row)

        btn_auto = QPushButton("Auto-compute from Input Metadata")
        btn_auto.clicked.connect(self._auto_z)
        gl.addWidget(btn_auto)

        self.chk_invert_z = QCheckBox("Invert Z (swap top/bottom)")
        self.chk_invert_z.setToolTip(
            "Swap the relative distances to top and bottom. "
            "Use when the physical Z direction of the input differs from the atlas convention."
        )
        gl.addWidget(self.chk_invert_z)
        root.addWidget(g)

        self.sb_n_slices = QDoubleSpinBox()
        self.sb_n_slices.setRange(1, 2000)
        self.sb_n_slices.setValue(20)
        self.sb_n_slices.setDecimals(0)
        self.sb_n_slices.setSingleStep(1)
        row = QHBoxLayout()
        lbl_slices = QLabel("Interpolation slices")
        lbl_slices.setToolTip(
            "Number of Z slices in the output 3D volume. "
            "Auto-compute sets this to input Z count so output matches input shape."
        )
        row.addWidget(lbl_slices)
        row.addWidget(self.sb_n_slices)
        root.addLayout(row)

        # --- Build mode ---
        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Build mode:"))
        self.combo_build_mode = QComboBox()
        self.combo_build_mode.addItems(["Full Sample", "3-Slice Preview"])
        self.combo_build_mode.setToolTip(
            "Full Sample: compute every Z slice (accurate, slower).\n"
            "3-Slice Preview: compute top/mid/bot only, Z-interpolate (fast preview)."
        )
        row_mode.addWidget(self.combo_build_mode)
        root.addLayout(row_mode)

        row_res = QHBoxLayout()
        row_res.addWidget(QLabel("Atlas resolution:"))
        self.combo_atlas_res = QComboBox()
        self.combo_atlas_res.addItem("25 µm")
        self.combo_atlas_res.setToolTip(
            "25 µm: standard resolution (fast, ~308 MB).\n"
            "10 µm: higher detail boundaries (~4.8 GB, loaded on demand)."
        )
        row_res.addWidget(self.combo_atlas_res)
        root.addLayout(row_res)

        self.chk_ccf_meshes = QCheckBox("CCF mesh polygons (precomputed)")
        self.chk_ccf_meshes.setChecked(self.state.region_meshes is not None)
        self.chk_ccf_meshes.setEnabled(self.state.region_meshes is not None)
        self.chk_ccf_meshes.setToolTip(
            "Extract selected regions from CCF surface meshes:\n"
            "plane ∩ mesh → warp vertices → fillPoly at output resolution.\n"
            "This is the extraction path with smooth ID boundaries.\n"
            "Needs region_meshes_25um.npz and Tab 3 selection."
        )
        root.addWidget(self.chk_ccf_meshes)

        self.chk_smooth_contours = QCheckBox("Smooth region boundaries (vector)")
        self.chk_smooth_contours.setChecked(True)
        self.chk_smooth_contours.setToolTip(
            "With CCF meshes: simplify/Chaikin polygons in *output pixels*\n"
            "before fill (smooth extract mask, then fill cracks).\n"
            "Without meshes: contour→scale→fill on raster labels."
        )
        root.addWidget(self.chk_smooth_contours)

        self.lbl_smooth_status = QLabel("")
        self.lbl_smooth_status.setStyleSheet("color: gray; font-size: 11px;")
        self.lbl_smooth_status.setWordWrap(True)
        root.addWidget(self.lbl_smooth_status)

        row_thresh = QHBoxLayout()
        row_thresh.addWidget(QLabel("Threshold:"))
        self.sb_threshold = QDoubleSpinBox()
        self.sb_threshold.setRange(0.05, 0.95)
        self.sb_threshold.setValue(0.50)
        self.sb_threshold.setDecimals(2)
        self.sb_threshold.setSingleStep(0.05)
        self.sb_threshold.setToolTip(
            "Used for 3-Slice Preview Z-interpolation only."
        )
        row_thresh.addWidget(self.sb_threshold)
        root.addLayout(row_thresh)

        row_soften = QHBoxLayout()
        row_soften.addWidget(QLabel("Simplify (px):"))
        self.sb_soften = QDoubleSpinBox()
        self.sb_soften.setRange(0.0, 25.0)
        self.sb_soften.setValue(8.0)
        self.sb_soften.setDecimals(1)
        self.sb_soften.setSingleStep(1.0)
        self.sb_soften.setToolTip(
            "Polygon simplification for region boundaries (pixels).\n"
            "Larger = smoother. Display-size volumes need ~6–12."
        )
        row_soften.addWidget(self.sb_soften)
        root.addLayout(row_soften)

        row_morph = QHBoxLayout()
        row_morph.addWidget(QLabel("Morphology (px):"))
        self.sb_morphology = QDoubleSpinBox()
        self.sb_morphology.setRange(-5, 5)
        self.sb_morphology.setValue(0)
        self.sb_morphology.setDecimals(0)
        self.sb_morphology.setSingleStep(1)
        self.sb_morphology.setToolTip(
            "Post-build per-slice dilate (+) or erode (-) in pixels.\n"
            "0 = no change."
        )
        row_morph.addWidget(self.sb_morphology)
        root.addLayout(row_morph)

        self.lbl_morph_status = QLabel("")
        self.lbl_morph_status.setStyleSheet("color: gray; font-size: 11px;")
        self.lbl_morph_status.setWordWrap(True)
        root.addWidget(self.lbl_morph_status)

        self.chk_ccf_meshes.stateChanged.connect(self._update_build_option_states)
        self.chk_smooth_contours.stateChanged.connect(self._update_build_option_states)
        self.combo_build_mode.currentTextChanged.connect(self._update_build_option_states)
        self.sb_morphology.valueChanged.connect(self._update_build_option_states)

        btn = QPushButton("Build 3D Volume")
        btn.clicked.connect(self._build_volume)
        root.addWidget(btn)

        self.progress = QProgressBar()
        root.addWidget(self.progress)

        g2 = QGroupBox("Export")
        gl2 = QVBoxLayout(g2)
        btn_nrrd = QPushButton("Save as NRRD")
        btn_nrrd.clicked.connect(self._save_nrrd)
        gl2.addWidget(btn_nrrd)
        btn_npz = QPushButton("Save as NPZ")
        btn_npz.clicked.connect(self._save_npz)
        gl2.addWidget(btn_npz)
        root.addWidget(g2)

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(200)
        root.addWidget(self.info)
        root.addStretch()

    # ------------------------------------------------------------------
    def _on_registration_changed(self):
        self.state.mark_volume_stale("registration or regions changed")
        self._update_build_option_states()

    def _update_stale_label(self):
        if self.state.volume_stale:
            reason = self.state.volume_stale_reason or "upstream data changed"
            self.lbl_volume_stale.setText(
                f"Volume may be outdated ({reason}). Rebuild before Tab 5 overlay."
            )
            self.lbl_volume_stale.show()
        else:
            self.lbl_volume_stale.hide()

    def _update_build_option_states(self):
        match_input = (
            self.state.input_image is not None
            and self.state.composite_gray is not None
        )
        preview = self.combo_build_mode.currentText() == "3-Slice Preview"
        has_regions = bool(self.state.selected_region_ids)
        morph_px = int(self.sb_morphology.value())

        if self.chk_ccf_meshes.isChecked() and self.state.region_meshes is None:
            self.lbl_smooth_status.setText(
                "CCF meshes not loaded — build region_meshes_25um.npz first."
            )
        elif self.chk_ccf_meshes.isChecked() and not has_regions:
            self.lbl_smooth_status.setText(
                "Select regions in Tab 3 (required for CCF mesh path)."
            )
        elif self.chk_smooth_contours.isChecked() and not match_input and not self.chk_ccf_meshes.isChecked():
            self.lbl_smooth_status.setText(
                "Smooth contours requires Input + composite (Tab 0 Create Composite)."
            )
        elif (self.chk_smooth_contours.isChecked() or preview) and not has_regions:
            self.lbl_smooth_status.setText("Select regions in Tab 3 (required for smooth / preview).")
        else:
            self.lbl_smooth_status.setText("")

        if morph_px != 0 and not has_regions:
            self.lbl_morph_status.setText(
                "Morphology requires regions selected in Tab 3."
            )
        else:
            self.lbl_morph_status.setText("")

    def _auto_z(self):
        """Compute atlas Z planes from absolute Z distances (reference→top/bottom).

        Uses the distances stored by Tab0 composite creation:
          dist_to_top_um    = z_top - reference_z  (negative)
          dist_to_bottom_um = z_bottom - reference_z (positive)

        These are converted to atlas voxel offsets from the current
        affine pos_z (which should correspond to the matched/target slice).
        """
        dt = self.state.dist_to_top_um
        db = self.state.dist_to_bottom_um
        if dt == 0 and db == 0:
            self.info.append("No Z distance info. Create composite first.")
            return

        atlas_res = self.state.atlas.resolution_um  # 25 µm per voxel
        atlas_z_mid = self.state.affine.pos_z       # atlas Z of matched slice

        # Convert microscopy µm distances → atlas voxel offsets
        # Invert: swap top/bottom (use db for top, dt for bottom)
        invert = self.chk_invert_z.isChecked()
        if invert:
            atlas_z_top = atlas_z_mid + db / atlas_res
            atlas_z_bot = atlas_z_mid + dt / atlas_res
        else:
            atlas_z_top = atlas_z_mid + dt / atlas_res
            atlas_z_bot = atlas_z_mid + db / atlas_res

        self.sb_z_top.setValue(atlas_z_top)
        self.sb_z_mid.setValue(atlas_z_mid)
        self.sb_z_bot.setValue(atlas_z_bot)

        # Also set interpolation slices = input Z count (so output matches input shape)
        if self.state.input_image is not None:
            nz_in = self.state.input_image.shape[0]
            self.sb_n_slices.setValue(nz_in)
            self.info.append(f"Interpolation slices set to {nz_in} (input Z count)\n")

        inv_note = " [inverted]" if invert else ""
        self.info.append(
            f"Reference Z (abs): {self.state.z_ref_um:.2f} µm "
            f"(target={self.state.target_z_um:.2f}, matched={self.state.matched_z_um:.2f})\n"
            f"Input Z range:    {self.state.z_top_um:.2f} .. {self.state.z_bottom_um:.2f} µm\n"
            f"Distance top/bot: {dt:.2f} / {db:.2f} µm{inv_note}\n"
            f"Atlas Z voxels:   top={atlas_z_top:.1f}, mid={atlas_z_mid:.1f}, bot={atlas_z_bot:.1f}"
        )

    # ------------------------------------------------------------------
    def _build_volume(self):
        QCoreApplication.instance().setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            self._build_volume_impl()
        finally:
            QCoreApplication.instance().restoreOverrideCursor()

    def _build_volume_impl(self):
        sync_markers_from_viewer(self.viewer, self.state)

        atlas = self.state.atlas
        if atlas.annotation is None:
            self.info.append("No annotation volume loaded.")
            return

        z_top = self.sb_z_top.value()
        z_mid = self.sb_z_mid.value()
        z_bot = self.sb_z_bot.value()
        n_slices = int(self.sb_n_slices.value())
        invert = self.chk_invert_z.isChecked()
        threshold = self.sb_threshold.value()
        preview_mode = self.combo_build_mode.currentText() == "3-Slice Preview"
        morph_px = int(self.sb_morphology.value())

        if preview_mode:
            ans = QMessageBox.warning(
                self,
                "3-Slice Preview",
                "3-Slice Preview uses Z-interpolation between three atlas slices.\n"
                "It is for quick preview only — not for publication counts.\n"
                "Tab 5 will use index-proportional Z (not absolute µm).\n\n"
                "Use Full Sample for accurate overlay and counting.\n\n"
                "Continue with Preview?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        # --- Atlas resolution selection ---
        use_hires = self.combo_atlas_res.currentText() == "10 µm"
        atlas_ann = None
        if use_hires:
            self.info.append("Loading 10 µm annotation (this may take a moment)...")
            QCoreApplication.processEvents()
            atlas_ann = atlas.load_annotation_hires()
            if atlas_ann is None:
                self.info.append("10 µm annotation file not found. Falling back to 25 µm.")
                use_hires = False
        if atlas_ann is None:
            atlas_ann = atlas.annotation

        # Coordinate scaling: UI Z values are in 25 µm voxel units.
        # When using 10 µm, convert to 10 µm voxel space.
        coord_factor = 1.0
        if use_hires:
            coord_factor = atlas.resolution_um / atlas.annotation_hires_resolution_um

        # Output shape for extract_slice: always use the 25 µm atlas dimensions.
        # This keeps the 2D slice at the same pixel grid regardless of atlas
        # resolution. The position/scale params handle the coordinate mapping.
        if use_hires and atlas.annotation is not None:
            _, ny_atlas, nx_atlas = atlas.annotation.shape
        else:
            _, ny_atlas, nx_atlas = atlas_ann.shape
        markers = self.state.markers

        # Output shape: match input when available, else composite or atlas native
        match_input = (
            self.state.input_image is not None
            and self.state.composite_gray is not None
        )
        if match_input:
            nz_in, in_h, in_w = self.state.input_image.shape
            off_row, off_col = self.state.input_offset_px
            scale = self.state.input_scale
            comp_in_h = max(1, int(in_h * scale))
            comp_in_w = max(1, int(in_w * scale))
            comp_h, comp_w = self.state.composite_gray.shape[:2]
            r0 = int(round(off_row))
            c0 = int(round(off_col))
            cr0 = max(0, r0)
            cc0 = max(0, c0)
            cr1 = min(comp_h, r0 + comp_in_h)
            cc1 = min(comp_w, c0 + comp_in_w)
            out_h, out_w = in_h, in_w
        elif self.state.composite_gray is not None:
            comp_h, comp_w = self.state.composite_gray.shape[:2]
            out_h, out_w = comp_h, comp_w
            cr0, cr1, cc0, cc1 = 0, comp_h, 0, comp_w
        else:
            comp_h, comp_w = ny_atlas, nx_atlas
            out_h, out_w = comp_h, comp_w
            cr0, cr1, cc0, cc1 = 0, comp_h, 0, comp_w

        base_params = AffineParams.from_dict(self.state.affine.to_dict())
        if use_hires:
            base_params.pos_x *= coord_factor
            base_params.pos_y *= coord_factor
            base_params.pos_z *= coord_factor
            base_params.scale_x *= coord_factor
            base_params.scale_y *= coord_factor
        use_smooth = self.chk_smooth_contours.isChecked() and match_input
        use_meshes = (
            self.chk_ccf_meshes.isChecked()
            and self.state.region_meshes is not None
        )
        has_composite = self.state.composite_gray is not None

        if self.chk_smooth_contours.isChecked() and not match_input and not use_meshes:
            self.info.append("Smooth contours ignored: create composite with Input (Tab 0) first.")
        if morph_px != 0 and not self.state.selected_region_ids:
            self.info.append("Morphology ignored: select regions in Tab 3 first.")

        needs_regions = use_smooth or preview_mode or morph_px != 0 or use_meshes
        if needs_regions and not self.state.selected_region_ids:
            self.info.append(
                "Select regions in Tab 3 first "
                "(required for mesh / smooth / preview / morphology)."
            )
            if use_hires:
                del atlas_ann
            return
        sel_ids = list(self.state.selected_region_ids) if needs_regions else []
        base_dict = base_params.to_dict()

        if use_meshes and use_hires:
            self.info.append(
                "CCF meshes are 25 µm — using mesh path at 25 µm "
                "(10 µm atlas extract skipped)."
            )
            use_hires = False
            coord_factor = 1.0
            atlas_ann = atlas.annotation
            _, ny_atlas, nx_atlas = atlas_ann.shape
            base_params = AffineParams.from_dict(self.state.affine.to_dict())
            base_dict = base_params.to_dict()

        # Pre-compute warp maps once (raster path only)
        warp_map_x, warp_map_y = None, None
        if markers and not use_meshes:
            warp_shape = (comp_h, comp_w)
            warp_map_x, warp_map_y = NonlinearTransform.build_remap(
                markers, warp_shape, warp_shape
            )

        # QuickNII-style: sample cut plane at display resolution (not native→NEAREST)
        ds = float(base_dict.get("display_scale", 1.0))
        if has_composite:
            extract_h = max(1, int(comp_h * ds))
            extract_w = max(1, int(comp_w * ds))
        else:
            extract_h, extract_w = ny_atlas, nx_atlas
        extract_params = AffineTransform.hires_params(
            base_params, (ny_atlas, nx_atlas), (extract_h, extract_w),
        )

        process_kw = dict(
            base_params_dict=base_dict,
            comp_h=comp_h,
            comp_w=comp_w,
            cr0=cr0,
            cr1=cr1,
            cc0=cc0,
            cc1=cc1,
            out_h=out_h,
            out_w=out_w,
            use_smooth=use_smooth and not use_meshes,
            sel_ids=tuple(sel_ids),
            has_composite=has_composite,
            match_input=match_input,
            warp_map_x=warp_map_x,
            warp_map_y=warp_map_y,
            threshold=threshold,
            simplify_px=float(self.sb_soften.value()) if use_smooth else -1.0,
        )

        def _run_postprocess(raw_slices: np.ndarray, progress_max: int) -> np.ndarray:
            n = raw_slices.shape[0]
            out_vol = np.zeros((n, out_h, out_w), dtype=np.int32)
            self.progress.setMaximum(progress_max)
            self.progress.setValue(0)
            max_workers = _volume_worker_cap(n, use_smooth, len(sel_ids))
            if n == 1 or max_workers == 1:
                for i in range(n):
                    out_vol[i] = process_extracted_slice(raw_slices[i], **process_kw)
                    self.progress.setValue(i + 1)
                    QCoreApplication.processEvents()
            else:
                args_list = [(i, raw_slices[i], process_kw) for i in range(n)]
                done = 0
                from ..utils.volume_build import process_extracted_slice_arg
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(process_extracted_slice_arg, a): a[0]
                        for a in args_list
                    }
                    for future in as_completed(futures):
                        idx, slice_2d = future.result()
                        out_vol[idx] = slice_2d
                        done += 1
                        self.progress.setValue(done)
                        QCoreApplication.processEvents()
            self.progress.setValue(progress_max)
            return out_vol

        def _run_mesh_volume(z_values: np.ndarray, progress_max: int) -> np.ndarray:
            from ..utils.mesh_slice import render_regions_from_meshes
            store = self.state.region_meshes
            n = int(z_values.size)
            out_vol = np.zeros((n, out_h, out_w), dtype=np.int32)
            self.progress.setMaximum(progress_max)
            self.progress.setValue(0)
            simp = float(self.sb_soften.value()) if self.chk_smooth_contours.isChecked() else -1.0
            missing = [rid for rid in sel_ids if not store.has_region(rid)]
            if missing:
                self.info.append(
                    f"Meshes missing for {len(missing)} selected ID(s) "
                    f"(e.g. {missing[:5]}); those regions will be empty."
                )
            for i, z in enumerate(z_values.tolist()):
                p = AffineParams.from_dict(base_dict)
                p.pos_z = float(z)
                out_vol[i] = render_regions_from_meshes(
                    store,
                    p,
                    sel_ids,
                    extract_shape=(ny_atlas, nx_atlas),
                    base_params_dict=base_dict,
                    comp_h=comp_h,
                    comp_w=comp_w,
                    cr0=cr0,
                    cr1=cr1,
                    cc0=cc0,
                    cc1=cc1,
                    out_h=out_h,
                    out_w=out_w,
                    has_composite=has_composite,
                    match_input=match_input,
                    markers=markers or None,
                    simplify_px=simp,
                )
                self.progress.setValue(i + 1)
                if i % 2 == 0:
                    QCoreApplication.processEvents()
            self.progress.setValue(progress_max)
            return out_vol

        if preview_mode and n_slices < 3:
            self.info.append("3-Slice Preview requires at least 3 interpolation slices.")
            preview_mode = False

        if use_meshes:
            self.info.append(
                f"Mesh polygon path: {len(sel_ids)} region(s), "
                f"{len(self.state.region_meshes)} meshes loaded"
            )

        if preview_mode:
            three_z = np.array([z_top, z_mid, z_bot], dtype=np.float32) * coord_factor
            if use_meshes:
                self.info.append("Meshing 3 preview slices…")
                QCoreApplication.processEvents()
                slices_3 = list(_run_mesh_volume(three_z, progress_max=3))
            else:
                self.info.append("Batch-extracting 3 preview slices…")
                QCoreApplication.processEvents()
                raw_3 = AffineTransform.extract_slices_batch(
                    atlas_ann, extract_params, three_z, (extract_h, extract_w),
                    is_annotation=True,
                )
                slices_3 = list(_run_postprocess(raw_3, progress_max=3))
            volume = interpolate_z_linear(
                slices_3, n_slices, sel_ids,
                invert=invert, threshold=threshold,
            )
        else:
            if invert:
                z_values = np.linspace(z_bot, z_top, n_slices)
            else:
                z_values = np.linspace(z_top, z_bot, n_slices)
            z_scaled = z_values.astype(np.float32) * coord_factor

            if use_meshes:
                self.info.append(f"Mesh-slicing {n_slices} planes…")
                QCoreApplication.processEvents()
                volume = _run_mesh_volume(z_scaled, progress_max=n_slices)
            else:
                self.info.append(f"Batch-extracting {n_slices} atlas slices…")
                QCoreApplication.processEvents()
                raw_all = AffineTransform.extract_slices_batch(
                    atlas_ann, extract_params, z_scaled, (extract_h, extract_w),
                    is_annotation=True,
                )
                volume = _run_postprocess(raw_all, progress_max=n_slices)

        # --- Post-build morphology (dilate/erode) ---
        morph_note = ""
        if morph_px != 0 and sel_ids:
            ksize = abs(morph_px) * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            is_dilate = morph_px > 0
            for z in range(volume.shape[0]):
                sl = volume[z]
                if is_dilate:
                    h, w = sl.shape
                    acc = np.zeros((h, w, len(sel_ids)), dtype=np.float32)
                    for i, rid in enumerate(sel_ids):
                        mask = (sl == rid).astype(np.uint8)
                        acc[:, :, i] = cv2.dilate(mask, kernel).astype(np.float32)
                    idx = np.argmax(acc, axis=-1)
                    max_val = np.max(acc, axis=-1)
                    new_sl = sl.copy()
                    dilated_area = max_val > 0
                    for i, rid in enumerate(sel_ids):
                        new_sl[(idx == i) & dilated_area] = rid
                    volume[z] = new_sl
                else:
                    # Erode: per-ID erode is safe (no overlap)
                    for rid in sel_ids:
                        mask = (sl == rid).astype(np.uint8)
                        eroded = cv2.erode(mask, kernel)
                        sl[(mask > 0) & (eroded == 0)] = 0
                    volume[z] = sl
            morph_note = f", morph={morph_px:+d}px"

        # Free hi-res annotation if loaded
        if use_hires:
            del atlas_ann
            import gc; gc.collect()

        self.state.volume_annotation = volume
        # Store actual atlas Z at volume[0] and volume[-1], accounting for Z inversion.
        # When invert=True, linspace(z_bot, z_top) means volume[0]=z_bot, volume[-1]=z_top.
        if invert:
            self.state.volume_z_start_vox = z_bot
            self.state.volume_z_end_vox   = z_top
        else:
            self.state.volume_z_start_vox = z_top
            self.state.volume_z_end_vox   = z_bot
        self.state.volume_z_mid_vox   = z_mid
        self.state.volume_z_is_preview = preview_mode
        self.state.clear_volume_stale()
        n_regions = len(np.unique(volume)) - 1
        inv_note = " (Z inverted)" if invert else ""
        if use_smooth:
            smooth_note = f" (vector-smooth simplify={float(self.sb_soften.value()):.1f}px)"
        else:
            smooth_note = ""
        mode_note = " [3-slice preview]" if preview_mode else " [full sample]"
        res_note = " [10 µm]" if use_hires else ""
        self.info.append(
            f"3D volume built: {volume.shape}, {n_regions} regions"
            f"{inv_note}{smooth_note}{mode_note}{res_note}, threshold={threshold:.2f}{morph_note}"
        )
        self._show_layers()

    # ------------------------------------------------------------------
    def _show_layers(self):
        vol = self.state.volume_annotation
        if vol is None:
            return
        if "3D Volume" in self.viewer.layers:
            self.viewer.layers["3D Volume"].data = vol
        else:
            self.viewer.add_labels(
                vol, name="3D Volume", opacity=0.4,
                metadata={"is_region_id_layer": True},
            )

    def _default_save_path(self, suffix: str, ext: str) -> str:
        """Default save path: input image directory + input stem + suffix + ext."""
        if self.state.input_path:
            p = Path(self.state.input_path)
            return str(p.parent / f"{p.stem}{suffix}.{ext}")
        return f"volume_annotation.{ext}"

    def _save_nrrd(self):
        if self.state.volume_annotation is None:
            self.info.append("Build volume first.")
            return
        default = self._default_save_path("_volume", "nrrd")
        path, _ = QFileDialog.getSaveFileName(self, "Save NRRD", default,
                                               "NRRD (*.nrrd)")
        if not path:
            return
        if NRRD_OK:
            nrrd_lib.write(path, self.state.volume_annotation)
            self.info.append(f"Saved {path}")
        else:
            self.info.append("nrrd library not available. Use Save as NPZ instead.")

    def _save_npz(self):
        if self.state.volume_annotation is None:
            self.info.append("Build volume first.")
            return
        default = self._default_save_path("_volume", "npz")
        path, _ = QFileDialog.getSaveFileName(self, "Save NPZ", default,
                                               "NPZ (*.npz)")
        if not path:
            return
        np.savez_compressed(path, volume=self.state.volume_annotation)
        self.info.append(f"Saved {path}")

    def activate(self):
        missing = []
        if self.state.atlas.annotation is None:
            missing.append("Atlas annotation (load CCF data)")
        if self.state.composite_gray is None:
            missing.append("Composite (Tab 0)")
        if self.state.atlas_template_slice is None:
            missing.append("Affine registration (Tab 1 — adjust pose; slice updates live)")
        if missing:
            self.lbl_guard.setText("Prerequisites: " + ", ".join(missing))
            self.lbl_guard.show()
        else:
            self.lbl_guard.hide()
        self._update_build_option_states()
        self._update_stale_label()
        # Refresh 10 µm availability
        has_hires = self.state.atlas.annotation_hires_path is not None
        if self.combo_atlas_res.count() == 1 and has_hires:
            self.combo_atlas_res.addItem("10 µm")
        elif self.combo_atlas_res.count() == 2 and not has_hires:
            self.combo_atlas_res.removeItem(1)
            self.combo_atlas_res.setCurrentIndex(0)
        if "3D Volume" in self.viewer.layers:
            self.viewer.layers["3D Volume"].visible = True
        for name in ["Composite", "Composite Gray", "Atlas Slice", "Warped Atlas",
                      "Marker Source", "Marker Target", "Annotation",
                      "Region Mask", "Overlap", "Input Mask", "Cropped"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def deactivate(self):
        if "3D Volume" in self.viewer.layers:
            self.viewer.layers["3D Volume"].visible = False

    def get_tab_prefs(self) -> dict:
        return {
            "z_top": self.sb_z_top.value(),
            "z_mid": self.sb_z_mid.value(),
            "z_bot": self.sb_z_bot.value(),
            "n_slices": int(self.sb_n_slices.value()),
            "invert_z": self.chk_invert_z.isChecked(),
            "smooth_contours": self.chk_smooth_contours.isChecked(),
            "ccf_meshes": self.chk_ccf_meshes.isChecked(),
            "threshold": self.sb_threshold.value(),
            "soften_sigma": self.sb_soften.value(),  # legacy key; value is simplify_px
            "simplify_px": self.sb_soften.value(),
            "morphology": int(self.sb_morphology.value()),
            "build_mode": self.combo_build_mode.currentText(),
            "atlas_res": self.combo_atlas_res.currentText(),
        }

    def apply_tab_prefs(self, prefs: dict) -> None:
        if not prefs:
            return
        if "z_top" in prefs:
            self.sb_z_top.setValue(float(prefs["z_top"]))
        if "z_mid" in prefs:
            self.sb_z_mid.setValue(float(prefs["z_mid"]))
        if "z_bot" in prefs:
            self.sb_z_bot.setValue(float(prefs["z_bot"]))
        if "n_slices" in prefs:
            self.sb_n_slices.setValue(int(prefs["n_slices"]))
        if "invert_z" in prefs:
            self.chk_invert_z.setChecked(bool(prefs["invert_z"]))
        if "smooth_contours" in prefs:
            self.chk_smooth_contours.setChecked(bool(prefs["smooth_contours"]))
        if "ccf_meshes" in prefs and self.chk_ccf_meshes.isEnabled():
            self.chk_ccf_meshes.setChecked(bool(prefs["ccf_meshes"]))
        if "threshold" in prefs:
            self.sb_threshold.setValue(float(prefs["threshold"]))
        if "simplify_px" in prefs:
            self.sb_soften.setValue(float(prefs["simplify_px"]))
        elif "soften_sigma" in prefs:
            # Older projects stored σ; map roughly to simplify px
            self.sb_soften.setValue(max(1.0, float(prefs["soften_sigma"]) * 1.5))
        if "morphology" in prefs:
            self.sb_morphology.setValue(int(prefs["morphology"]))
        if "build_mode" in prefs:
            idx = self.combo_build_mode.findText(str(prefs["build_mode"]))
            if idx >= 0:
                self.combo_build_mode.setCurrentIndex(idx)
        if "atlas_res" in prefs:
            idx = self.combo_atlas_res.findText(str(prefs["atlas_res"]))
            if idx >= 0:
                self.combo_atlas_res.setCurrentIndex(idx)
        self._update_build_option_states()
