"""
Tab 3 — Resize annotation to composite pixel size, select brain regions.
"""

import json
from pathlib import Path

import numpy as np
import cv2
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QListWidget, QListWidgetItem, QLineEdit, QTextEdit,
)
from qtpy.QtCore import Qt, QCoreApplication
from qtpy.QtGui import QCursor
import napari

from ..models.project_state import ProjectState
from ..transforms.nonlinear import NonlinearTransform
from ..transforms.affine import AffineTransform


class Tab3Regions(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._annotation_composite = None  # annotation in composite pixel space (H, W) int32
        self._build_ui()
        state.warp_changed.connect(self._on_warp_changed)
        state.atlas_slice_changed.connect(self._on_warp_changed)

    def _build_ui(self):
        root = QVBoxLayout(self)

        btn = QPushButton("Build Annotation in Composite Space")
        btn.clicked.connect(self._build_annotation)
        root.addWidget(btn)

        g = QGroupBox("Brain Regions in Slice")
        gl = QVBoxLayout(g)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search region...")
        self.search.textChanged.connect(self._filter_list)
        gl.addWidget(self.search)

        self.region_list = QListWidget()
        self.region_list.setSelectionMode(QListWidget.MultiSelection)
        self.region_list.itemSelectionChanged.connect(self._on_selection_changed)
        gl.addWidget(self.region_list)
        root.addWidget(g)

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(120)
        root.addWidget(self.info)
        root.addStretch()

    # ------------------------------------------------------------------
    def _build_annotation(self):
        QCoreApplication.instance().setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            self._build_annotation_impl()
        finally:
            QCoreApplication.instance().restoreOverrideCursor()

    def _build_annotation_impl(self):
        """Use the warped annotation (already at composite resolution)."""
        ann = self.state.warped_annotation
        if ann is None:
            ann = self.state.atlas_annot_slice
        if ann is None:
            self.info.append("No annotation slice – run Tab 1 first.")
            return
        if self.state.composite_gray is None:
            self.info.append("No composite – run Tab 0 first.")
            return

        # warped_annotation / atlas_annot_slice are already resized to
        # composite dimensions by Tab 1 / Tab 2, so use directly.
        self._annotation_composite = ann.copy().astype(np.int32)

        # Populate region list
        full = self._annotation_composite
        unique_ids = np.unique(full)
        unique_ids = unique_ids[unique_ids != 0]
        self.region_list.clear()
        for rid in sorted(unique_ids):
            rid = int(rid)
            name = self.state.atlas.region_name(rid)
            acr = self.state.atlas.region_acronym(rid)
            count = int(np.sum(full == rid))
            item = QListWidgetItem(f"[{acr}] {name}  ({count:,} px)")
            item.setData(Qt.UserRole, rid)
            self.region_list.addItem(item)

        self.info.append(f"Annotation mapped to composite: {len(unique_ids)} regions found")
        self._save_affine_and_markers_auto()
        self._show_annotation_layer()

    def _save_affine_and_markers_auto(self):
        """Save affine and nonlinear (markers) params next to the Input file (same format as Tab2)."""
        if not self.state.input_path:
            return
        p = Path(self.state.input_path)
        path = p.parent / f"{p.stem}_markers.json"
        data = {
            "affine": self.state.affine.to_dict(),
            "markers": {
                str(k): {"source": list(v["source"]), "target": list(v["target"])}
                for k, v in self.state.markers.items()
            },
        }
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            self.info.append(f"Saved params to {path.name}")
        except OSError as e:
            self.info.append(f"Could not save params: {e}")

    def _filter_list(self, text: str):
        text_lower = text.lower()
        for i in range(self.region_list.count()):
            item = self.region_list.item(i)
            item.setHidden(text_lower not in item.text().lower())

    def _on_selection_changed(self):
        ids = []
        for item in self.region_list.selectedItems():
            ids.append(item.data(Qt.UserRole))
        self.state.selected_region_ids = ids
        self._update_region_mask()
        self.state.regions_changed.emit()

    def _update_region_mask(self):
        if self._annotation_composite is None:
            return
        mask = np.zeros_like(self._annotation_composite, dtype=bool)
        for rid in self.state.selected_region_ids:
            mask |= (self._annotation_composite == rid)
        self.state.region_mask = mask

        if "Region Mask" in self.viewer.layers:
            self.viewer.layers["Region Mask"].data = mask.astype(np.int32)
        else:
            self.viewer.add_labels(
                mask.astype(np.int32), name="Region Mask",
                opacity=0.4,
            )

    def _on_warp_changed(self):
        pass  # user can re-click "Build Annotation" to refresh

    def _show_annotation_layer(self):
        if self._annotation_composite is None:
            return
        if "Annotation" in self.viewer.layers:
            self.viewer.layers["Annotation"].data = self._annotation_composite
        else:
            self.viewer.add_labels(
                self._annotation_composite, name="Annotation",
                opacity=0.35,
                metadata={"is_region_id_layer": True},
            )

    def activate(self):
        if self.state.composite_gray is not None:
            if "Composite Gray" not in self.viewer.layers:
                self.viewer.add_image(self.state.composite_gray, name="Composite Gray",
                                       colormap="gray")
            self.viewer.layers["Composite Gray"].visible = True

        for name in ["Annotation", "Region Mask"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = True
        for name in ["Composite", "Input Mask", "Atlas Slice", "Warped Atlas",
                      "Marker Source", "Marker Target", "Overlap", "Cropped", "3D Volume"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def deactivate(self):
        for name in ["Annotation", "Region Mask"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False
