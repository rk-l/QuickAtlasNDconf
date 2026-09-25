"""
Tab 2 — Nonlinear adjustment with interactive markers on Napari.
"""

import numpy as np
import json
from pathlib import Path
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QTextEdit, QFileDialog, QDoubleSpinBox,
)
from qtpy.QtCore import QTimer, Qt, QCoreApplication
from qtpy.QtGui import QCursor
import napari

from ..models.project_state import ProjectState, AffineParams
from ..transforms.nonlinear import NonlinearTransform
from ..utils.markers import sync_markers_from_viewer


class Tab2Nonlinear(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._build_ui()
        state.atlas_slice_changed.connect(self._on_atlas_changed)
        state.markers_changed.connect(self._on_markers_changed)

    def _build_ui(self):
        root = QVBoxLayout(self)

        g1 = QGroupBox("Markers")
        l1 = QVBoxLayout(g1)
        self.lbl_count = QLabel("Markers: 0")
        l1.addWidget(self.lbl_count)

        info = QLabel(
            "Place markers:\n"
            "1. Select 'Marker Source' layer, add points on atlas features\n"
            "2. Select 'Marker Target' layer, add matching points on composite\n"
            "3. Click 'Apply Warp' to deform atlas\n"
            "\n"
            "Tip: Switch to Select mode to drag/adjust placed markers."
        )
        info.setWordWrap(True)
        l1.addWidget(info)

        # --- Mode toggle ---
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.btn_add_src = QPushButton("Add Source")
        self.btn_add_src.clicked.connect(lambda: self._set_mode("Marker Source", "add"))
        mode_row.addWidget(self.btn_add_src)
        self.btn_add_tgt = QPushButton("Add Target")
        self.btn_add_tgt.clicked.connect(lambda: self._set_mode("Marker Target", "add"))
        mode_row.addWidget(self.btn_add_tgt)
        self.btn_select = QPushButton("Select / Move")
        self.btn_select.clicked.connect(self._set_select_mode)
        mode_row.addWidget(self.btn_select)
        l1.addLayout(mode_row)

        btn_row = QHBoxLayout()
        btn_del = QPushButton("Delete Selected")
        btn_del.clicked.connect(self._delete_selected)
        btn_row.addWidget(btn_del)
        btn_clear = QPushButton("Clear All")
        btn_clear.clicked.connect(self._clear_markers)
        btn_row.addWidget(btn_clear)
        l1.addLayout(btn_row)

        apply_row = QHBoxLayout()
        btn_apply = QPushButton("Apply Warp")
        btn_apply.clicked.connect(self._apply_warp)
        apply_row.addWidget(btn_apply)
        l1.addLayout(apply_row)

        io_row = QHBoxLayout()
        btn_save = QPushButton("Save Markers")
        btn_save.clicked.connect(self._save_markers)
        io_row.addWidget(btn_save)
        btn_load = QPushButton("Load Markers")
        btn_load.clicked.connect(self._load_markers)
        io_row.addWidget(btn_load)
        l1.addLayout(io_row)
        root.addWidget(g1)

        g2 = QGroupBox("Display")
        l2 = QVBoxLayout(g2)
        row = QHBoxLayout()
        row.addWidget(QLabel("Atlas opacity"))
        self.sb_alpha = QDoubleSpinBox()
        self.sb_alpha.setRange(0, 1)
        self.sb_alpha.setValue(0.4)
        self.sb_alpha.setSingleStep(0.05)
        self.sb_alpha.setDecimals(2)
        self.sb_alpha.valueChanged.connect(self._opacity_changed)
        row.addWidget(self.sb_alpha)
        l2.addLayout(row)
        root.addWidget(g2)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(150)
        root.addWidget(self.log)
        root.addStretch()

    # ------------------------------------------------------------------
    def _ensure_point_layers(self):
        """Create Points layers for marker source / target if not present."""
        if "Marker Source" not in self.viewer.layers:
            self.viewer.add_points(
                np.empty((0, 2)), name="Marker Source",
                face_color="cyan", border_color="white", size=12,
                symbol="cross",
            )
        if "Marker Target" not in self.viewer.layers:
            self.viewer.add_points(
                np.empty((0, 2)), name="Marker Target",
                face_color="magenta", border_color="white", size=12,
                symbol="x",
            )
        self._connect_marker_layer_events()

    def _connect_marker_layer_events(self):
        """Sync state.markers whenever points are added, moved, or deleted."""
        for name in ("Marker Source", "Marker Target"):
            layer = self.viewer.layers[name]
            if getattr(layer, "_qa_marker_sync", False):
                continue
            layer.events.data.connect(self._on_marker_layers_changed)
            layer._qa_marker_sync = True

    def _on_marker_layers_changed(self, event=None):
        sync_markers_from_viewer(self.viewer, self.state)
        n = len(self.state.markers)
        self.lbl_count.setText(f"Markers: {n}")
        self.state.mark_volume_stale("markers edited")

    def _set_mode(self, layer_name: str, mode: str):
        """Switch a point layer to the given mode and make it active."""
        self._ensure_point_layers()
        layer = self.viewer.layers[layer_name]
        self.viewer.layers.selection.active = layer
        layer.mode = mode
        self.log.append(f"{layer_name}: {mode} mode")

    def _set_select_mode(self):
        """Put both marker layers into select mode for drag/adjust."""
        self._ensure_point_layers()
        for name in ["Marker Source", "Marker Target"]:
            self.viewer.layers[name].mode = "select"
        # Activate whichever has more points, or Source by default
        active = "Marker Source"
        if "Marker Target" in self.viewer.layers:
            if len(self.viewer.layers["Marker Target"].data) > 0:
                active = "Marker Target"
        self.viewer.layers.selection.active = self.viewer.layers[active]
        self.log.append("Select mode: click to select, drag to move")

    def _delete_selected(self):
        """Delete selected points from the active point layer."""
        active = self.viewer.layers.selection.active
        if active is None or active.name not in ("Marker Source", "Marker Target"):
            self.log.append("Select a marker layer first")
            return
        selected = list(active.selected_data)
        if not selected:
            self.log.append("No points selected")
            return
        # Remove selected points (indices in descending order to preserve indexing)
        data = list(active.data)
        for idx in sorted(selected, reverse=True):
            if idx < len(data):
                data.pop(idx)
        active.data = np.array(data) if data else np.empty((0, 2))
        active.selected_data = set()
        self.log.append(f"Deleted {len(selected)} point(s) from {active.name}")
        self._sync_markers_from_layers()

    def _sync_markers_from_layers(self):
        """Read marker pairs from the two Points layers."""
        self._ensure_point_layers()
        n = sync_markers_from_viewer(self.viewer, self.state)
        self.lbl_count.setText(f"Markers: {n}")

    # ------------------------------------------------------------------
    def _apply_warp(self):
        QCoreApplication.instance().setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            self._apply_warp_impl()
        finally:
            QCoreApplication.instance().restoreOverrideCursor()

    def _apply_warp_impl(self):
        """Warp template + annotation for registration. Region-boundary soften is Tab 3/4 only."""
        self._sync_markers_from_layers()
        tpl = self.state.atlas_template_slice
        if tpl is None:
            self.log.append("No atlas slice - go to Tab 1 first.")
            return

        markers = self.state.markers
        if len(markers) == 0:
            self.state.warped_template = tpl.copy()
            self.state.warped_annotation = (
                self.state.atlas_annot_slice.copy()
                if self.state.atlas_annot_slice is not None else None
            )
        else:
            self.state.warped_template = NonlinearTransform.apply_warp(tpl, markers)
            if self.state.atlas_annot_slice is not None:
                self.state.warped_annotation = NonlinearTransform.apply_warp(
                    self.state.atlas_annot_slice, markers, is_annotation=True
                )
            else:
                self.state.warped_annotation = None

        self.state.warp_changed.emit()
        self._show_layers()
        self.log.append(f"Warp applied ({len(markers)} markers)")

    def _clear_markers(self):
        self.state.markers.clear()
        if "Marker Source" in self.viewer.layers:
            self.viewer.layers["Marker Source"].data = np.empty((0, 2))
        if "Marker Target" in self.viewer.layers:
            self.viewer.layers["Marker Target"].data = np.empty((0, 2))
        self.lbl_count.setText("Markers: 0")
        self._apply_warp()

    # ------------------------------------------------------------------
    def _save_markers(self):
        self._sync_markers_from_layers()
        from pathlib import Path
        default = "markers.json"
        if self.state.input_path:
            ip = Path(self.state.input_path)
            default = str(ip.with_name(f"{ip.stem}_markers.json"))
        path, _ = QFileDialog.getSaveFileName(self, "Save Markers", default,
                                               "JSON (*.json)")
        if not path:
            return
        data = {
            "affine": self.state.affine.to_dict(),
            "markers": {
                str(k): {"source": list(v["source"]), "target": list(v["target"])}
                for k, v in self.state.markers.items()
            },
            "selected_region_ids": list(self.state.selected_region_ids),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        self.log.append(f"Saved to {path}")

    def load_markers_from_file(self, path: str):
        """Load markers+affine from file, update state and viewer."""
        import json
        with open(path) as f:
            data = json.load(f)
        # affine
        if 'affine' in data:
            self.state.affine = AffineParams.from_dict(data['affine'])
            self.state.affine_changed.emit()
        # markers
        md = {}
        for k, v in data.get('markers', {}).items():
            idx = int(k)
            md[idx] = {
                'source': tuple(v['source']),
                'target': tuple(v['target']),
            }
        self.state.markers = md
        if "selected_region_ids" in data:
            self.state.selected_region_ids = [int(x) for x in data["selected_region_ids"]]
            self.state.regions_changed.emit()
        self.state.markers_changed.emit()

    def _on_markers_changed(self):
        # Update point layers from state.markers
        self._ensure_point_layers()
        src_pts, tgt_pts = [], []
        for k, v in sorted(self.state.markers.items()):
            src = v.get('source')
            tgt = v.get('target')
            if src and tgt:
                src_pts.append([src[1], src[0]])
                tgt_pts.append([tgt[1], tgt[0]])
        self.viewer.layers['Marker Source'].data = np.array(src_pts) if src_pts else np.empty((0, 2))
        self.viewer.layers['Marker Target'].data = np.array(tgt_pts) if tgt_pts else np.empty((0, 2))
        self.lbl_count.setText(f"Markers: {len(self.state.markers)}")
        self._apply_warp()

    def _load_markers(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Markers", "",
                                               "JSON (*.json)")
        if not path:
            return
        with open(path) as f:
            data = json.load(f)
        # Restore affine
        if "affine" in data:
            self.state.affine = AffineParams.from_dict(data["affine"])
        # Restore markers
        src_pts, tgt_pts = [], []
        self.state.markers = {}
        for k, v in data.get("markers", {}).items():
            idx = int(k)
            self.state.markers[idx] = {
                "source": tuple(v["source"]),
                "target": tuple(v["target"]),
            }
            src_pts.append([v["source"][1], v["source"][0]])  # (row, col)
            tgt_pts.append([v["target"][1], v["target"][0]])

        self._ensure_point_layers()
        self.viewer.layers["Marker Source"].data = np.array(src_pts) if src_pts else np.empty((0, 2))
        self.viewer.layers["Marker Target"].data = np.array(tgt_pts) if tgt_pts else np.empty((0, 2))
        self.lbl_count.setText(f"Markers: {len(self.state.markers)}")
        if "selected_region_ids" in data:
            self.state.selected_region_ids = [int(x) for x in data["selected_region_ids"]]
            self.state.regions_changed.emit()
        self.log.append(f"Loaded {len(self.state.markers)} markers from {path}")
        if "affine" in data:
            self.state.affine_changed.emit()
        else:
            self._apply_warp()

    # ------------------------------------------------------------------
    def _opacity_changed(self):
        if "Warped Atlas" in self.viewer.layers:
            self.viewer.layers["Warped Atlas"].opacity = self.sb_alpha.value()

    def _on_atlas_changed(self):
        """When Tab 1 updates the atlas slice, re-warp if we have markers."""
        if self.state.markers:
            self._apply_warp()
        else:
            self.state.warped_template = (
                self.state.atlas_template_slice.copy()
                if self.state.atlas_template_slice is not None else None
            )
            self.state.warped_annotation = (
                self.state.atlas_annot_slice.copy()
                if self.state.atlas_annot_slice is not None else None
            )

    def _show_layers(self):
        # grayscale composite background
        if self.state.composite_gray is not None:
            if "Composite Gray" not in self.viewer.layers:
                self.viewer.add_image(self.state.composite_gray, name="Composite Gray",
                                       colormap="gray")
            else:
                self.viewer.layers["Composite Gray"].data = self.state.composite_gray

        wt = self.state.warped_template
        if wt is not None:
            if "Warped Atlas" in self.viewer.layers:
                layer = self.viewer.layers["Warped Atlas"]
                layer.data = wt
                layer.translate = [0, 0]
            else:
                self.viewer.add_image(
                    wt, name="Warped Atlas",
                    colormap="cyan", opacity=self.sb_alpha.value(),
                    blending="additive",
                )

        self._ensure_point_layers()

    def activate(self):
        if self.state.warped_template is None and self.state.atlas_template_slice is not None:
            self.state.warped_template = self.state.atlas_template_slice.copy()
            self.state.warped_annotation = (
                self.state.atlas_annot_slice.copy()
                if self.state.atlas_annot_slice is not None else None
            )
        self._show_layers()
        for name in ["Composite Gray", "Warped Atlas", "Marker Source", "Marker Target"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = True
        for name in ["Atlas Slice", "Composite", "Input Mask",
                      "Annotation", "Region Mask", "Overlap", "Cropped", "3D Volume"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def deactivate(self):
        for name in ["Marker Source", "Marker Target", "Warped Atlas"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False
