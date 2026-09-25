"""
Main application — creates Napari viewer + control panel dock widget.
"""

import napari
import numpy as np
from pathlib import Path
from qtpy.QtWidgets import QWidget, QVBoxLayout, QTabWidget, QLabel

from ..models.project_state import ProjectState
from .tab0_composite import Tab0Composite
from .tab1_affine import Tab1Affine
from .tab2_nonlinear import Tab2Nonlinear
from .tab3_regions import Tab3Regions
from .tab4_volume import Tab4Volume
from .tab5_overlap import Tab5Overlap
from .tab6_pvcount import Tab6Pvcount


class NapariAtlasApp:
    """Top-level application object."""

    def __init__(self, ccf_path: str = "../ccf_data",
                 target_path: str = None, input_path: str = None,
                 project_path: str = None,
                 affine_path: str = None, markers_path: str = None):
        self.state = ProjectState()
        self.state.ccf_path = ccf_path

        # Load atlas --------------------------------------------------
        ccf = Path(ccf_path)
        template_files = [
            ("ara_nissl_25.nrrd", "Nissl"),
            ("average_template_25.nrrd", "Average"),
        ]
        for tpl, name in template_files:
            p = ccf / tpl
            if p.exists():
                self.state.atlas.load_template(p, name)
            else:
                print(f"[App] template not found: {p}")
        ann_p = ccf / "annotation_25.nrrd"
        if ann_p.exists():
            self.state.atlas.load_annotation(ann_p)
        else:
            print(f"[App] annotation not found: {ann_p}")
        ann_10 = ccf / "annotation_10.nrrd"
        if ann_10.exists():
            self.state.atlas.annotation_hires_path = ann_10
            print(f"[App] 10 µm annotation available: {ann_10}")
        ont_p = ccf / "ontology.json"
        if ont_p.exists():
            self.state.atlas.load_ontology(ont_p)
        else:
            print(f"[App] ontology not found: {ont_p}")

        from ..models.region_meshes import RegionMeshStore, default_mesh_path
        mesh_p = default_mesh_path(ccf, self.state.atlas.resolution_um)
        if mesh_p.exists():
            try:
                self.state.region_meshes = RegionMeshStore.load(mesh_p)
                print(
                    f"[App] region meshes: {mesh_p.name} "
                    f"({len(self.state.region_meshes)} regions)"
                )
            except Exception as e:
                print(f"[App] failed to load region meshes {mesh_p}: {e}")
        else:
            print(
                f"[App] region meshes not found: {mesh_p} "
                f"(optional; build with tools/build_ccf_region_meshes.py)"
            )

        # Napari viewer -----------------------------------------------
        self.viewer = napari.Viewer(title="QuickAtlas v13")

        # Build control panel -----------------------------------------
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.tab0 = Tab0Composite(self.viewer, self.state, app=self)
        self.tab1 = Tab1Affine(self.viewer, self.state)
        self.tab2 = Tab2Nonlinear(self.viewer, self.state)
        self.tab3 = Tab3Regions(self.viewer, self.state)
        self.tab4 = Tab4Volume(self.viewer, self.state)
        self.tab5 = Tab5Overlap(self.viewer, self.state)
        self.tab6_pvcount = Tab6Pvcount(self.viewer, self.state)

        self.tabs.addTab(self.tab0, "0. Composite")
        self.tabs.addTab(self.tab1, "1. Affine")
        self.tabs.addTab(self.tab2, "2. Nonlinear")
        self.tabs.addTab(self.tab3, "3. Regions")
        self.tabs.addTab(self.tab4, "4. 3D Volume")
        self.tabs.addTab(self.tab5, "5. Overlap")
        self.tabs.addTab(self.tab6_pvcount, "6. Count")

        self.tabs.currentChanged.connect(self._on_tab_change)

        # Region name at cursor (mouse-over tooltip style)
        self.lbl_region_at_cursor = QLabel("At cursor: —")
        self.lbl_region_at_cursor.setStyleSheet("color: gray; font-size: 11px;")
        self.lbl_region_at_cursor.setWordWrap(True)
        layout.addWidget(self.lbl_region_at_cursor)

        self.viewer.window.add_dock_widget(panel, area="right",
                                           name="QuickAtlas")

        # Connect cursor position → show atlas region name under mouse
        self.viewer.cursor.events.position.connect(self._on_cursor_position)

        # Auto-load files from CLI arguments -------------------------
        if project_path:
            self.tab0.load_project_path(project_path)
        elif target_path or input_path:
            self.tab0.load_from_paths(target_path=target_path,
                                      input_path=input_path)
        if markers_path and not project_path:
            self.tab2.load_markers_from_file(markers_path)
        elif affine_path and not project_path and not markers_path:
            self.tab1.load_params_from_file(affine_path)

    # -----------------------------------------------------------------
    def _format_region_at_cursor(self, rid: int) -> str:
        name = self.state.atlas.region_name(rid)
        acr = self.state.atlas.region_acronym(rid)
        text = f"At cursor: [{acr}] {name}"
        if getattr(self.state, "pvcount_counts", None) and rid in self.state.pvcount_counts:
            text += f"  count={self.state.pvcount_counts[rid]}"
        return text

    @staticmethod
    def _sample_label_value(layer, pos):
        try:
            data_coords = layer.world_to_data(pos)
            val = layer.get_value(data_coords)
        except Exception:
            return None
        if val is None:
            return None
        try:
            rid = int(val)
        except (TypeError, ValueError):
            return None
        return rid if rid != 0 else None

    def _sample_array_at_overlay(self, arr, pos):
        """Sample 2D int labels using Atlas Overlay / Composite world coords."""
        if arr is None:
            return None
        arr = np.asarray(arr)
        if arr.ndim != 2:
            return None
        for name in ("Atlas Overlay", "Composite Gray", "Annotation"):
            if name not in self.viewer.layers:
                continue
            layer = self.viewer.layers[name]
            try:
                r, c = layer.world_to_data(pos)
                ri, ci = int(round(r)), int(round(c))
            except Exception:
                continue
            if 0 <= ri < arr.shape[0] and 0 <= ci < arr.shape[1]:
                rid = int(arr[ri, ci])
                return rid if rid != 0 else None
        return None

    def _on_cursor_position(self, event=None):
        """Update 'At cursor' label with atlas region name under the mouse."""
        pos = self.viewer.cursor.position
        if pos is None:
            self.lbl_region_at_cursor.setText("At cursor: —")
            return

        region_layers = []
        for layer in self.viewer.layers:
            if layer.metadata.get("is_region_id_layer"):
                region_layers.append(layer)
        if not region_layers:
            for name in ("Region IDs 3D", "3D Volume", "Annotation",
                         "PVcount Region IDs 3D", "PVcount Region Mask 3D"):
                if name in self.viewer.layers:
                    region_layers.append(self.viewer.layers[name])

        # 1) Visible label layers (Annotation, 3D volume, …)
        for layer in region_layers:
            if not layer.visible:
                continue
            rid = self._sample_label_value(layer, pos)
            if rid is not None:
                self.lbl_region_at_cursor.setText(self._format_region_at_cursor(rid))
                return

        # 2) Atlas Overlay is RGB — look up IDs from hidden Annotation / state
        if "Atlas Overlay" in self.viewer.layers and self.viewer.layers["Atlas Overlay"].visible:
            if "Annotation" in self.viewer.layers:
                rid = self._sample_label_value(self.viewer.layers["Annotation"], pos)
                if rid is not None:
                    self.lbl_region_at_cursor.setText(self._format_region_at_cursor(rid))
                    return
            for arr in (
                getattr(self.tab3, "_annotation_composite", None),
                self.state.warped_annotation,
                self.state.atlas_annot_slice,
            ):
                rid = self._sample_array_at_overlay(arr, pos)
                if rid is not None:
                    self.lbl_region_at_cursor.setText(self._format_region_at_cursor(rid))
                    return

        self.lbl_region_at_cursor.setText("At cursor: —")

    def _on_tab_change(self, index: int):
        """Refresh the active tab's layers when the user switches."""
        tabs = [self.tab0, self.tab1, self.tab2, self.tab3,
            self.tab4, self.tab5, self.tab6_pvcount]
        for i, t in enumerate(tabs):
            if i == index:
                if hasattr(t, "activate"):
                    t.activate()
            else:
                if hasattr(t, "deactivate"):
                    t.deactivate()

    def run(self):
        napari.run()
