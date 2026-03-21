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
    QCheckBox, QComboBox,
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
from ..utils.smooth_resize import resize_annotation_smooth, interpolate_z_linear


def _compute_one_slice(arg):
    """
    Worker for parallel volume build. Returns (index, slice_2d).
    arg: (i, zv, atlas_annotation, base_params_dict, comp_h, comp_w,
         cr0, cr1, cc0, cc1, out_h, out_w, use_smooth, sel_ids,
         ny_atlas, nx_atlas, has_composite, match_input,
         warp_map_x, warp_map_y, threshold)
    """
    (i, zv, atlas_annotation, base_params_dict, comp_h, comp_w,
     cr0, cr1, cc0, cc1, out_h, out_w, use_smooth, sel_ids,
     ny_atlas, nx_atlas, has_composite, match_input,
     warp_map_x, warp_map_y, threshold) = arg

    p = AffineParams.from_dict(dict(base_params_dict))
    p.pos_z = zv

    ann_slice = AffineTransform.extract_slice(
        atlas_annotation, p, (ny_atlas, nx_atlas), is_annotation=True
    ).astype(np.int32)
    ann_slice = ann_slice[::-1, :]

    ds = base_params_dict.get("display_scale", 1.0)
    if has_composite:
        scaled_h = max(1, int(comp_h * ds))
        scaled_w = max(1, int(comp_w * ds))
    else:
        scaled_h = max(1, int(ann_slice.shape[0] * ds))
        scaled_w = max(1, int(ann_slice.shape[1] * ds))

    if use_smooth:
        ann_slice_f = np.where(
            np.isin(ann_slice, sel_ids), ann_slice.astype(np.int32), 0
        )
        ann_scaled = resize_annotation_smooth(
            ann_slice_f, (scaled_h, scaled_w), list(sel_ids), threshold=threshold
        )
    else:
        ann_scaled = cv2.resize(
            ann_slice.astype(np.int32), (scaled_w, scaled_h),
            interpolation=cv2.INTER_NEAREST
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

    # Warp step — use pre-computed maps (computed once in _build_volume)
    if warp_map_x is not None:
        if use_smooth:
            ann_slice = NonlinearTransform.warp_annotation_smooth(
                ann_slice, warp_map_x, warp_map_y,
                list(sel_ids), threshold=threshold
            )
        else:
            ann_slice = NonlinearTransform.remap_nearest(
                ann_slice, warp_map_x, warp_map_y
            )

    if match_input:
        region_crop = ann_slice[cr0:cr1, cc0:cc1]
        if use_smooth:
            crop_f = np.where(
                np.isin(region_crop, sel_ids), region_crop.astype(np.int32), 0
            )
            ann_slice = resize_annotation_smooth(
                crop_f, (out_h, out_w), list(sel_ids), threshold=threshold
            )
        else:
            ann_slice = cv2.resize(
                region_crop.astype(np.int32), (out_w, out_h),
                interpolation=cv2.INTER_NEAREST
            )

    return (i, ann_slice)


class Tab4Volume(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)

        self.lbl_guard = QLabel("")
        self.lbl_guard.setStyleSheet("color: red; font-weight: bold;")
        self.lbl_guard.setWordWrap(True)
        self.lbl_guard.hide()
        root.addWidget(self.lbl_guard)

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

        self.chk_smooth_contours = QCheckBox("Smooth contours")
        self.chk_smooth_contours.setToolTip(
            "When ON: use per-region LINEAR resize + LINEAR warp + argmax for smooth XY boundaries.\n"
            "Requires regions selected in Tab 3."
        )
        root.addWidget(self.chk_smooth_contours)

        row_thresh = QHBoxLayout()
        row_thresh.addWidget(QLabel("Threshold:"))
        self.sb_threshold = QDoubleSpinBox()
        self.sb_threshold.setRange(0.05, 0.95)
        self.sb_threshold.setValue(0.50)
        self.sb_threshold.setDecimals(2)
        self.sb_threshold.setSingleStep(0.05)
        self.sb_threshold.setToolTip(
            "Boundary threshold for smooth contours / Z interpolation.\n"
            "Lower = fatter regions, higher = thinner regions."
        )
        row_thresh.addWidget(self.sb_threshold)
        root.addLayout(row_thresh)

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
    def _auto_z(self):
        """Compute atlas Z planes from absolute Z distances (matched→top/bottom).

        Uses the distances stored by Tab0 composite creation:
          dist_to_top_um    = z_top - matched_z  (negative)
          dist_to_bottom_um = z_bottom - matched_z (positive)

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
            f"Matched Z (abs):  {self.state.matched_z_um:.2f} µm\n"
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
        has_composite = self.state.composite_gray is not None

        # Both smooth and 3-slice preview require region selection
        needs_regions = use_smooth or preview_mode
        if needs_regions and not self.state.selected_region_ids:
            self.info.append("Select regions in Tab 3 first (required for smooth / preview).")
            if use_hires:
                del atlas_ann
            return
        sel_ids = list(self.state.selected_region_ids) if needs_regions else []
        base_dict = base_params.to_dict()

        # Pre-compute warp maps once
        warp_map_x, warp_map_y = None, None
        if markers:
            warp_shape = (comp_h, comp_w)
            warp_map_x, warp_map_y = NonlinearTransform.build_remap(
                markers, warp_shape, warp_shape
            )

        def _make_slice_arg(i, zv):
            # Z values in UI are 25 µm voxel units; scale for hi-res
            zv_scaled = zv * coord_factor
            return (
                i, zv_scaled, atlas_ann, base_dict,
                comp_h, comp_w, cr0, cr1, cc0, cc1, out_h, out_w,
                use_smooth, tuple(sel_ids), ny_atlas, nx_atlas,
                has_composite, match_input,
                warp_map_x, warp_map_y, threshold,
            )

        if preview_mode and n_slices < 3:
            self.info.append("3-Slice Preview requires at least 3 interpolation slices.")
            preview_mode = False

        if preview_mode:
            # --- 3-Slice Preview: compute 3 slices, Z-interpolate ---
            self.progress.setMaximum(4)
            self.progress.setValue(0)

            three_z = [z_top, z_mid, z_bot]
            slices_3 = [None, None, None]
            for idx, zv in enumerate(three_z):
                _, s = _compute_one_slice(_make_slice_arg(idx, zv))
                slices_3[idx] = s
                self.progress.setValue(idx + 1)
                QCoreApplication.processEvents()

            volume = interpolate_z_linear(
                slices_3, n_slices, sel_ids,
                invert=invert, threshold=threshold,
            )
            self.progress.setValue(4)
        else:
            # --- Full Sample: compute every Z slice ---
            if invert:
                z_values = np.linspace(z_bot, z_top, n_slices)
            else:
                z_values = np.linspace(z_top, z_bot, n_slices)

            volume = np.zeros((n_slices, out_h, out_w), dtype=np.int32)
            self.progress.setMaximum(n_slices)
            self.progress.setValue(0)

            args_list = [_make_slice_arg(i, zv) for i, zv in enumerate(z_values)]

            max_workers = min(n_slices, (os.cpu_count() or 4))
            done = 0
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(_compute_one_slice, a): a[0] for a in args_list}
                for future in as_completed(futures):
                    idx, slice_2d = future.result()
                    volume[idx] = slice_2d
                    done += 1
                    self.progress.setValue(done)
                    QCoreApplication.processEvents()
            self.progress.setValue(n_slices)

        # --- Post-build morphology (dilate/erode) ---
        morph_px = int(self.sb_morphology.value())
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
        self.state.volume_z_top_vox = z_top
        self.state.volume_z_mid_vox = z_mid
        self.state.volume_z_bot_vox = z_bot
        n_regions = len(np.unique(volume)) - 1
        inv_note = " (Z inverted)" if invert else ""
        smooth_note = " (smooth)" if use_smooth else ""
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
            missing.append("Affine registration (Tab 1 — Update Slice)")
        if missing:
            self.lbl_guard.setText("Prerequisites: " + ", ".join(missing))
            self.lbl_guard.show()
        else:
            self.lbl_guard.hide()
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
