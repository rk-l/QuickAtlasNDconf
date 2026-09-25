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
    QDoubleSpinBox, QCheckBox,
)
from qtpy.QtCore import Qt, QCoreApplication
from qtpy.QtGui import QCursor
import napari

from ..models.project_state import ProjectState
from ..utils.smooth_resize import (
    vector_smooth_labels, quicknii_bilinear_overlay,
    smooth_outline_rgba,
)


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

        self.chk_meshes = QCheckBox("Rebuild from CCF meshes (precomputed)")
        self.chk_meshes.setChecked(False)
        self.chk_meshes.setEnabled(self.state.region_meshes is not None)
        self.chk_meshes.setToolTip(
            "Extract from CCF meshes (smooth ID masks at composite resolution):\n"
            "plane ∩ mesh → warp vertices → fillPoly.\n"
            "Turn on Smooth to Chaikin in output pixels (not atlas voxels)."
        )
        root.addWidget(self.chk_meshes)

        row_soft = QHBoxLayout()
        self.chk_soften = QCheckBox("Smooth region boundaries (vector)")
        self.chk_soften.setChecked(True)
        self.chk_soften.setToolTip(
            "With CCF meshes: simplify polygons in output pixels, then fill cracks.\n"
            "Without meshes: vectorize raster labels (can still look staircased)."
        )
        row_soft.addWidget(self.chk_soften)
        row_soft.addWidget(QLabel("Simplify (px):"))
        self.sb_soften = QDoubleSpinBox()
        self.sb_soften.setRange(0.0, 25.0)
        self.sb_soften.setValue(8.0)
        self.sb_soften.setDecimals(1)
        self.sb_soften.setSingleStep(1.0)
        self.sb_soften.setToolTip(
            "Polygon simplification in pixels. Larger = smoother borders.\n"
            "Display-resolution labels need ~6–12 to flatten 25 µm stairs."
        )
        row_soft.addWidget(self.sb_soften)
        root.addLayout(row_soft)

        self.chk_outline = QCheckBox("Outline only (QuickNII-style)")
        self.chk_outline.setChecked(False)
        self.chk_outline.setToolTip(
            "Display-only borders. Region extract / count always use filled masks\n"
            "(no gap between neighboring regions)."
        )
        self.chk_outline.stateChanged.connect(self._refresh_display_layers)
        root.addWidget(self.chk_outline)

        self.lbl_stale = QLabel("")
        self.lbl_stale.setStyleSheet("color: #c60; font-weight: bold;")
        self.lbl_stale.setWordWrap(True)
        root.addWidget(self.lbl_stale)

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
        """Map annotation into composite space (raster or mesh path)."""
        if self.state.composite_gray is None:
            self.info.append("No composite – run Tab 0 first.")
            return

        comp_h, comp_w = self.state.composite_gray.shape[:2]
        use_meshes = (
            self.chk_meshes.isChecked()
            and self.state.region_meshes is not None
        )

        if use_meshes:
            from ..utils.mesh_slice import render_regions_from_meshes
            from ..models.project_state import AffineParams
            store = self.state.region_meshes
            atlas = self.state.atlas
            if atlas.annotation is None:
                self.info.append("No annotation volume (needed for extract shape).")
                return
            _, ny, nx = atlas.annotation.shape
            params = AffineParams.from_dict(self.state.affine.to_dict())
            ids = [int(x) for x in store.region_ids.tolist()]
            self.info.append(f"Meshing {len(ids)} regions at current affine…")
            QCoreApplication.processEvents()
            ann_out = render_regions_from_meshes(
                store,
                params,
                ids,
                extract_shape=(ny, nx),
                base_params_dict=params.to_dict(),
                comp_h=comp_h,
                comp_w=comp_w,
                cr0=0,
                cr1=comp_h,
                cc0=0,
                cc1=comp_w,
                out_h=comp_h,
                out_w=comp_w,
                has_composite=True,
                match_input=False,
                markers=self.state.markers or None,
                simplify_px=float(self.sb_soften.value()) if self.chk_soften.isChecked() else -1.0,
            )
            self.info.append("Annotation rebuilt from CCF meshes")
        else:
            ann = self.state.warped_annotation
            if ann is None:
                ann = self.state.atlas_annot_slice
            if ann is None:
                self.info.append("No annotation slice – run Tab 1 first.")
                return

            # warped_annotation / atlas_annot_slice are already resized to
            # composite dimensions by Tab 1 / Tab 2, so use directly.
            ann_out = ann.copy().astype(np.int32)
            if self.chk_soften.isChecked():
                simp = float(self.sb_soften.value())
                ann_out = vector_smooth_labels(ann_out, simplify_px=simp)
                self.info.append(
                    f"Region boundaries vector-smoothed (simplify={simp:.1f} px)"
                )

        self._annotation_composite = ann_out

        prev_selected = set(self.state.selected_region_ids)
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
            if rid in prev_selected:
                item.setSelected(True)

        self._on_selection_changed()
        self.lbl_stale.setText("")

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
            "selected_region_ids": list(self.state.selected_region_ids),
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

    def _display_annotation(self):
        if self._annotation_composite is None:
            return None
        return self._annotation_composite

    def _refresh_display_layers(self):
        self._show_annotation_layer()
        self._update_region_mask()

    def _put_overlay(self, ov: np.ndarray):
        if "Atlas Overlay" in self.viewer.layers:
            lyr = self.viewer.layers["Atlas Overlay"]
            if lyr.data.shape != ov.shape:
                self.viewer.layers.remove("Atlas Overlay")
                self.viewer.add_image(
                    ov, name="Atlas Overlay", rgb=True, opacity=0.9,
                    blending="translucent",
                )
            else:
                lyr.data = ov
                lyr.visible = True
                lyr.opacity = 0.9 if self.chk_outline.isChecked() else 0.55
        else:
            self.viewer.add_image(
                ov, name="Atlas Overlay", rgb=True,
                opacity=0.9 if self.chk_outline.isChecked() else 0.55,
                blending="translucent",
            )

    def _update_region_mask(self):
        if self._annotation_composite is None:
            return
        mask = np.zeros_like(self._annotation_composite, dtype=bool)
        for rid in self.state.selected_region_ids:
            mask |= (self._annotation_composite == rid)
        self.state.region_mask = mask

        if self.chk_outline.isChecked():
            if "Region Mask" in self.viewer.layers:
                self.viewer.layers["Region Mask"].visible = False
            return

        show = mask.astype(np.int32)
        if "Region Mask" in self.viewer.layers:
            self.viewer.layers["Region Mask"].data = show
            self.viewer.layers["Region Mask"].visible = True
            self.viewer.layers["Region Mask"].opacity = 0.4
        else:
            self.viewer.add_labels(show, name="Region Mask", opacity=0.4)

    def _on_warp_changed(self):
        if self._annotation_composite is not None:
            self.lbl_stale.setText(
                "Registration changed — click Build Annotation to refresh the region list."
            )
            self.state.mark_volume_stale("warp or atlas slice changed")

    def _show_annotation_layer(self):
        data = self._display_annotation()
        if data is None:
            return
        if "Annotation" in self.viewer.layers:
            self.viewer.layers["Annotation"].data = data
        else:
            self.viewer.add_labels(
                data, name="Annotation",
                opacity=0.0,
                metadata={"is_region_id_layer": True},
            )
        self.viewer.layers["Annotation"].opacity = 0.0
        self.viewer.layers["Annotation"].visible = False

        color_of = self.state.atlas.region_color
        simp = float(self.sb_soften.value())
        if self.chk_outline.isChecked():
            ids = self.state.selected_region_ids or None
            ov = smooth_outline_rgba(
                self._annotation_composite, color_of,
                region_ids=ids, simplify_px=max(simp, 6.0), thickness=1,
            )
            self._put_overlay(ov)
            return

        if self.state.atlas.template is not None:
            _, ny, nx = self.state.atlas.template.shape
            ov = quicknii_bilinear_overlay(
                self._annotation_composite,
                self._annotation_composite.shape[:2],
                color_of,
                native_hw=(ny, nx),
            )
            self._put_overlay(ov)
        elif "Atlas Overlay" in self.viewer.layers:
            self.viewer.layers["Atlas Overlay"].visible = False

    def activate(self):
        if self.state.composite_gray is not None:
            if "Composite Gray" not in self.viewer.layers:
                self.viewer.add_image(self.state.composite_gray, name="Composite Gray",
                                       colormap="gray")
            self.viewer.layers["Composite Gray"].visible = True

        for name in ["Atlas Overlay"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = True
        if self._annotation_composite is not None:
            self._show_annotation_layer()
            self._update_region_mask()
        for name in ["Annotation"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False
        for name in ["Composite", "Input Mask", "Atlas Slice", "Warped Atlas",
                      "Marker Source", "Marker Target", "Overlap", "Cropped", "3D Volume"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def deactivate(self):
        for name in ["Annotation", "Region Mask"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False
