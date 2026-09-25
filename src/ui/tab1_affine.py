"""
Tab 1 — Atlas slice extraction + linear/affine overlay on composite (grayscale).
"""

import numpy as np
import cv2
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QDoubleSpinBox,
    QGroupBox, QPushButton, QFileDialog, QComboBox,
)
from qtpy.QtCore import QTimer
import napari
import json
from pathlib import Path

from ..models.project_state import ProjectState, AffineParams
from ..transforms.affine import AffineTransform
from ..utils.smooth_resize import quicknii_bilinear_overlay


def _spinbox(lo, hi, val, decimals=1, step=0.1):
    """Helper: create a QDoubleSpinBox."""
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setValue(val)
    sb.setDecimals(int(decimals))
    sb.setSingleStep(step)
    return sb


class Tab1Affine(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._debounce = QTimer()
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(150)
        self._debounce.timeout.connect(self._update_slice)
        self._build_ui()
        state.composite_changed.connect(self._on_composite)
        state.affine_changed.connect(self._on_affine_changed)

    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)

        # --- Template selector ---
        g0 = QGroupBox("Atlas Template")
        l0 = QHBoxLayout(g0)
        l0.addWidget(QLabel("Template"))
        self.cb_template = QComboBox()
        self._populate_templates()
        self.cb_template.currentTextChanged.connect(self._on_template_changed)
        l0.addWidget(self.cb_template)
        root.addWidget(g0)

        atlas_shape = self.state.atlas.shape  # (Z, Y, X)
        nz, ny, nx = atlas_shape if atlas_shape != (0, 0, 0) else (528, 320, 456)

        # --- 3D Position ---
        g1 = QGroupBox("3D Position (atlas voxels)")
        l1 = QVBoxLayout(g1)
        self.sb_pz = _spinbox(0, nz - 1, self.state.affine.pos_z, 0, 1)
        self.sb_py = _spinbox(0, ny - 1, self.state.affine.pos_y, 0, 1)
        self.sb_px = _spinbox(0, nx - 1, self.state.affine.pos_x, 0, 1)
        for lbl_text, sb in [("Z (A-P)", self.sb_pz), ("Y (D-V)", self.sb_py), ("X (L-R)", self.sb_px)]:
            row = QHBoxLayout()
            row.addWidget(QLabel(lbl_text))
            row.addWidget(sb)
            l1.addLayout(row)
            sb.valueChanged.connect(self._param_changed)
        root.addWidget(g1)

        # --- Rotation ---
        g2 = QGroupBox("Rotation (degrees)")
        l2 = QVBoxLayout(g2)
        self.sb_rx = _spinbox(-180, 180, self.state.affine.rot_x, 1, 0.5)
        self.sb_ry = _spinbox(-180, 180, self.state.affine.rot_y, 1, 0.5)
        self.sb_rz = _spinbox(-180, 180, self.state.affine.rot_z, 1, 0.5)
        for lbl_text, sb in [("Rot X", self.sb_rx), ("Rot Y", self.sb_ry), ("Rot Z", self.sb_rz)]:
            row = QHBoxLayout()
            row.addWidget(QLabel(lbl_text))
            row.addWidget(sb)
            l2.addLayout(row)
            sb.valueChanged.connect(self._param_changed)
        root.addWidget(g2)

        # --- Scale / Offset ---
        g3 = QGroupBox("Scale & Offset")
        l3 = QVBoxLayout(g3)
        self.sb_sx = _spinbox(0.1, 10, 1.0, 2, 0.05)
        self.sb_sy = _spinbox(0.1, 10, 1.0, 2, 0.05)
        self.sb_dscale = _spinbox(0.1, 50, 1.0, 2, 0.1)
        self.sb_ox = _spinbox(-5000, 5000, 0, 0, 5)
        self.sb_oy = _spinbox(-5000, 5000, 0, 0, 5)
        for lbl_text, sb in [
            ("Scale X", self.sb_sx), ("Scale Y", self.sb_sy),
            ("Disp scale", self.sb_dscale),
            ("Offset X (col)", self.sb_ox), ("Offset Y (row)", self.sb_oy),
        ]:
            row = QHBoxLayout()
            row.addWidget(QLabel(lbl_text))
            row.addWidget(sb)
            l3.addLayout(row)
            sb.valueChanged.connect(self._param_changed)
        root.addWidget(g3)

        # --- Opacity ---
        g4 = QGroupBox("Display")
        l4 = QVBoxLayout(g4)
        self.sb_alpha = _spinbox(0, 1, 0.4, 2, 0.05)
        row = QHBoxLayout()
        row.addWidget(QLabel("Atlas opacity"))
        row.addWidget(self.sb_alpha)
        l4.addLayout(row)
        self.sb_alpha.valueChanged.connect(self._opacity_changed)
        root.addWidget(g4)

        # --- Save / Load ---
        g5 = QGroupBox("Parameters")
        l5 = QHBoxLayout(g5)
        btn_save = QPushButton("Save")
        btn_save.clicked.connect(self._save_params)
        l5.addWidget(btn_save)
        btn_load = QPushButton("Load")
        btn_load.clicked.connect(self._load_params)
        l5.addWidget(btn_load)
        root.addWidget(g5)

        root.addStretch()

    # ------------------------------------------------------------------
    def _populate_templates(self):
        """Fill combo box with available template names."""
        self.cb_template.blockSignals(True)
        self.cb_template.clear()
        for name in self.state.atlas.template_names:
            self.cb_template.addItem(name)
        current = self.state.atlas.active_template_name
        idx = self.cb_template.findText(current)
        if idx >= 0:
            self.cb_template.setCurrentIndex(idx)
        self.cb_template.blockSignals(False)

    def _on_template_changed(self, name: str):
        """User selected a different atlas template."""
        self.state.atlas.set_active_template(name)
        self._update_slice()

    def _read_params(self):
        a = self.state.affine
        a.pos_z = self.sb_pz.value()
        a.pos_y = self.sb_py.value()
        a.pos_x = self.sb_px.value()
        a.rot_x = self.sb_rx.value()
        a.rot_y = self.sb_ry.value()
        a.rot_z = self.sb_rz.value()
        a.scale_x = self.sb_sx.value()
        a.scale_y = self.sb_sy.value()
        a.display_scale = self.sb_dscale.value()
        a.offset_x = self.sb_ox.value()
        a.offset_y = self.sb_oy.value()

    def _write_params(self):
        """Write state.affine values to spinboxes (without triggering updates)."""
        a = self.state.affine
        for sb, val in [
            (self.sb_pz, a.pos_z), (self.sb_py, a.pos_y), (self.sb_px, a.pos_x),
            (self.sb_rx, a.rot_x), (self.sb_ry, a.rot_y), (self.sb_rz, a.rot_z),
            (self.sb_sx, a.scale_x), (self.sb_sy, a.scale_y),
            (self.sb_dscale, a.display_scale),
            (self.sb_ox, a.offset_x), (self.sb_oy, a.offset_y),
        ]:
            sb.blockSignals(True)
            sb.setValue(val)
            sb.blockSignals(False)

    def _param_changed(self):
        self._read_params()
        self.state.mark_volume_stale("affine params edited")
        self._debounce.start()

    def _opacity_changed(self):
        a = self.sb_alpha.value()
        if "Atlas Slice" in self.viewer.layers:
            self.viewer.layers["Atlas Slice"].opacity = a
        if "Atlas Overlay" in self.viewer.layers:
            self.viewer.layers["Atlas Overlay"].opacity = a

    # ------------------------------------------------------------------
    def _update_slice(self):
        atlas = self.state.atlas
        if atlas.template is None:
            return

        params = self.state.affine
        nz, ny, nx = atlas.template.shape

        # Display: native extract + bilinear RGB (QuickNII mx:Image smoothing).
        # IDs: still dense-sampled so Tab 3/4 keep 1-px stairs, not 4-px blocks.
        comp = self.state.composite_gray
        ds = params.display_scale

        if comp is not None:
            ch, cw = comp.shape[:2]
            scaled_h = max(1, int(ch * ds))
            scaled_w = max(1, int(cw * ds))
        else:
            scaled_h = max(1, int(ny * ds))
            scaled_w = max(1, int(nx * ds))

        tpl_n = AffineTransform.extract_slice(atlas.template, params, (ny, nx))
        tpl_max = tpl_n.max()
        if tpl_max > 255:
            tpl_n = (tpl_n / tpl_max * 255).astype(np.uint8)
        else:
            tpl_n = np.clip(tpl_n, 0, 255).astype(np.uint8)
        tpl_n = tpl_n[::-1, :]
        tpl = cv2.resize(tpl_n, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)

        ann_n = None
        overlay = None
        ann = None
        if atlas.annotation is not None:
            ann_n = AffineTransform.extract_slice(
                atlas.annotation, params, (ny, nx), is_annotation=True,
            )[::-1]
            overlay = quicknii_bilinear_overlay(
                ann_n, (scaled_h, scaled_w), atlas.region_color,
            )
            hi = AffineTransform.hires_params(params, (ny, nx), (scaled_h, scaled_w))
            ann = AffineTransform.extract_slice(
                atlas.annotation, hi, (scaled_h, scaled_w), is_annotation=True,
            )[::-1]

        if comp is not None:
            ch, cw = comp.shape[:2]
            ox = int(round(params.offset_x))
            oy = int(round(params.offset_y))

            tpl_canvas = np.zeros((ch, cw), dtype=np.uint8)
            ov_nch = overlay.shape[2] if overlay is not None else 3
            ov_canvas = np.zeros((ch, cw, ov_nch), dtype=np.uint8)
            ann_canvas = np.zeros((ch, cw), dtype=np.int32) if ann is not None else None

            r0 = max(0, oy);  c0 = max(0, ox)
            r1 = min(ch, oy + scaled_h);  c1 = min(cw, ox + scaled_w)
            sr0 = max(0, -oy); sc0 = max(0, -ox)
            rh = r1 - r0;  rw = c1 - c0
            if rh > 0 and rw > 0:
                tpl_canvas[r0:r1, c0:c1] = tpl[sr0:sr0 + rh, sc0:sc0 + rw]
                if overlay is not None:
                    ov_canvas[r0:r1, c0:c1] = overlay[sr0:sr0 + rh, sc0:sc0 + rw]
                if ann_canvas is not None:
                    ann_canvas[r0:r1, c0:c1] = ann[sr0:sr0 + rh, sc0:sc0 + rw]

            self.state.atlas_template_slice = tpl_canvas
            self.state.atlas_overlay_rgb = ov_canvas if overlay is not None else None
            self.state.atlas_annot_slice = ann_canvas
        else:
            self.state.atlas_template_slice = tpl
            self.state.atlas_overlay_rgb = overlay
            self.state.atlas_annot_slice = ann

        self.state.atlas_slice_changed.emit()
        self._show_layers()

    # ------------------------------------------------------------------
    def _show_layers(self):
        tpl = self.state.atlas_template_slice
        if tpl is None:
            return

        # Show grayscale composite background
        if self.state.composite_gray is not None:
            if "Composite Gray" in self.viewer.layers:
                self.viewer.layers["Composite Gray"].data = self.state.composite_gray
            else:
                self.viewer.add_image(self.state.composite_gray, name="Composite Gray",
                                       colormap="gray", opacity=1.0)

        # Show atlas template slice overlay
        # (offset & scale already baked into composite-sized canvas)
        if "Atlas Slice" in self.viewer.layers:
            layer = self.viewer.layers["Atlas Slice"]
            layer.data = tpl
            layer.translate = [0, 0]
        else:
            self.viewer.add_image(
                tpl, name="Atlas Slice",
                colormap="cyan", opacity=self.sb_alpha.value() * 0.35,
                blending="additive",
            )

        ov = self.state.atlas_overlay_rgb
        if ov is not None:
            if "Atlas Overlay" in self.viewer.layers:
                lyr = self.viewer.layers["Atlas Overlay"]
                if lyr.data.shape != ov.shape:
                    self.viewer.layers.remove("Atlas Overlay")
                    self.viewer.add_image(
                        ov, name="Atlas Overlay",
                        rgb=True, opacity=self.sb_alpha.value(),
                        blending="translucent",
                    )
                else:
                    lyr.data = ov
            else:
                self.viewer.add_image(
                    ov, name="Atlas Overlay",
                    rgb=True, opacity=self.sb_alpha.value(),
                    blending="translucent",
                )

    def _on_composite(self):
        """When composite changes, refresh background and update atlas slice.

        Ensure the atlas template/annotation is resized to match the composite
        whenever the composite image is created or changed — this prevents the
        atlas annotation from remaining at native atlas resolution (e.g. 320x456)
        while the composite is much larger, which caused shape mismatches in
        downstream tabs (Compute Overlap).
        """
        # Refresh displayed composite gray
        if "Composite Gray" in self.viewer.layers:
            self.viewer.layers["Composite Gray"].data = self.state.composite_gray
        # Recompute atlas slice to match new composite size
        try:
            self._update_slice()
        except Exception as e:
            print(f"[Tab1] _update_slice on composite change failed: {e}")

    # ------------------------------------------------------------------
    def _save_params(self):
        # Suggest default filename in input directory if available
        from pathlib import Path
        default = "affine_params.json"
        if self.state.input_path:
            ip = Path(self.state.input_path)
            default = str(ip.with_name(f"{ip.stem}_affine.json"))
        path, _ = QFileDialog.getSaveFileName(self, "Save Parameters", default,
                                               "JSON (*.json)")
        if not path:
            return
        with open(path, "w") as f:
            json.dump(self.state.affine.to_dict(), f, indent=2)
        print(f"[Tab1] Saved params to {path}")

    def load_params_from_file(self, path: str):
        """Load affine params from given file and apply to UI/state."""
        import json
        with open(path) as f:
            data = json.load(f)
        self.state.affine = AffineParams.from_dict(data)
        self._write_params()
        self._update_slice()

    def _on_affine_changed(self):
        # State-affine updated externally (e.g. auto-load) -> update UI
        self._write_params()
        self._update_slice()

    def _load_params(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Parameters", "",
                                               "JSON (*.json)")
        if not path:
            return
        with open(path) as f:
            data = json.load(f)
        self.state.affine = AffineParams.from_dict(data)
        self._write_params()
        self._update_slice()
        print(f"[Tab1] Loaded params from {path}")

    # ------------------------------------------------------------------
    def activate(self):
        if self.state.atlas_template_slice is None:
            self._update_slice()
        else:
            self._show_layers()
        # show relevant layers
        for name in ["Composite Gray", "Atlas Slice", "Atlas Overlay"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = True
        # hide others
        for name in ["Composite", "Input Mask", "Warped Atlas", "Marker Source",
                      "Marker Target", "Annotation", "Region Mask", "Overlap",
                      "Cropped", "3D Volume"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def deactivate(self):
        pass
