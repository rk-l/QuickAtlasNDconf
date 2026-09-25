"""
Tab 0 — Load Target / Input nd2, build RGB composite + input mask.
"""

import numpy as np
import cv2
import json
from pathlib import Path
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QGroupBox, QTextEdit, QCheckBox, QSpinBox,
)
from qtpy.QtCore import Qt, QCoreApplication
from qtpy.QtGui import QCursor
import napari

from ..models.project_state import ProjectState
from ..utils.io import ImageIO
from ..utils.project_io import save_project, load_project_file, apply_project_to_state


class Tab0Composite(QWidget):
    def __init__(self, viewer: napari.Viewer, state: ProjectState, app=None):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._app = app
        self._build_ui()

    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)

        # --- Target ---
        g1 = QGroupBox("Target Image (large XY, single Z)")
        l1 = QVBoxLayout(g1)
        btn_t = QPushButton("Load Target .nd2")
        btn_t.clicked.connect(self._load_target)
        l1.addWidget(btn_t)
        self.lbl_target = QLabel("No target loaded")
        l1.addWidget(self.lbl_target)
        root.addWidget(g1)

        # --- Input ---
        g2 = QGroupBox("Input Image (XYZ stack)")
        l2 = QVBoxLayout(g2)
        btn_i = QPushButton("Load Input .nd2")
        btn_i.clicked.connect(self._load_input)
        l2.addWidget(btn_i)
        self.lbl_input = QLabel("No input loaded")
        l2.addWidget(self.lbl_input)
        btn_reload = QPushButton("Reload Params/Markers")
        btn_reload.clicked.connect(self._reload_saved_params_markers)
        l2.addWidget(btn_reload)
        root.addWidget(g2)

        g_proj = QGroupBox("Project")
        lp = QVBoxLayout(g_proj)
        row_p = QHBoxLayout()
        btn_save_p = QPushButton("Save Project…")
        btn_save_p.clicked.connect(self._save_project)
        row_p.addWidget(btn_save_p)
        btn_open_p = QPushButton("Open Project…")
        btn_open_p.clicked.connect(self._open_project)
        row_p.addWidget(btn_open_p)
        lp.addLayout(row_p)
        root.addWidget(g_proj)

        # --- Composite ---
        btn_comp = QPushButton("Create Composite")
        btn_comp.clicked.connect(self._create_composite)
        root.addWidget(btn_comp)

        self.chk_clahe = QCheckBox("CLAHE contrast enhancement")
        self.chk_clahe.setChecked(False)
        root.addWidget(self.chk_clahe)

        ch_row = QHBoxLayout()
        ch_row.addWidget(QLabel("Channel:"))
        self.sb_channel = QSpinBox()
        self.sb_channel.setRange(0, 7)
        self.sb_channel.setValue(0)
        self.sb_channel.setToolTip(
            "Channel index to load from multi-channel ND2 files (0-based).\n"
            "For fluorescence: 0 = first channel, 1 = second, etc."
        )
        ch_row.addWidget(self.sb_channel)
        ch_row.addStretch()
        root.addLayout(ch_row)

        # --- Info ---
        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(220)
        root.addWidget(self.info)
        root.addStretch()

    # ------------------------------------------------------------------
    def _load_target(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Target ND2", "",
            "ND2 (*.nd2);;Images (*.tif *.tiff *.png *.jpg);;All (*)"
        )
        if not path:
            return
        self._do_load_target(Path(path))

    def _load_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Input ND2", "",
            "ND2 (*.nd2);;Images (*.tif *.tiff *.png *.jpg);;All (*)"
        )
        if not path:
            return
        self._do_load_input(Path(path))

    # --- Core load logic (reusable from CLI / dialog) -----------------
    def _do_load_target(self, p: Path):
        ch = self.sb_channel.value()
        img = ImageIO.load_nd2(p, channel=ch) if p.suffix.lower() == ".nd2" else ImageIO.load_image(p)
        if img.ndim == 3:
            img = img[0]  # take first Z if multi-Z
        if self.chk_clahe.isChecked():
            img = ImageIO.enhance_clahe(img)
        self.state.target_image = img
        self.state.target_meta = ImageIO.extract_nd2_metadata(p) if p.suffix.lower() == ".nd2" else {}
        self.state.target_path = str(p)
        self.lbl_target.setText(f"{p.name}  {img.shape}")
        self._log(f"Target: {p.name}, shape={img.shape}, ch={ch}")
        self._log_meta("Target", self.state.target_meta)

    def _do_load_input(self, p: Path):
        ch = self.sb_channel.value()
        img = ImageIO.load_nd2(p, channel=ch) if p.suffix.lower() == ".nd2" else ImageIO.load_image(p)
        if img.ndim == 2:
            img = img[np.newaxis, ...]  # ensure 3D
        if self.chk_clahe.isChecked():
            for z in range(img.shape[0]):
                img[z] = ImageIO.enhance_clahe(img[z])
        self.state.input_image = img
        self.state.input_meta = ImageIO.extract_nd2_metadata(p) if p.suffix.lower() == ".nd2" else {}
        self.state.input_path = str(p)
        self.lbl_input.setText(f"{p.name}  {img.shape}")
        self._log(f"Input: {p.name}, shape={img.shape}, ch={ch}")
        self._log_meta("Input", self.state.input_meta)

        # Attempt to auto-load parameters / markers saved alongside the input
        try:
            import json
            inp_path = Path(self.state.input_path)
            markers_file = inp_path.with_name(f"{inp_path.stem}_markers.json")
            affine_file = inp_path.with_name(f"{inp_path.stem}_affine.json")
            # Prefer markers file since it may contain affine + markers
            if markers_file.exists():
                with open(markers_file, 'r') as f:
                    data = json.load(f)
                # affine
                if 'affine' in data:
                    from ..models.project_state import AffineParams
                    self.state.affine = AffineParams.from_dict(data['affine'])
                    try:
                        self.state.affine_changed.emit()
                    except Exception as e:
                        print(f"[Tab0] affine_changed emit failed: {e}")
                # markers
                if 'markers' in data:
                    md = {}
                    for k, v in data['markers'].items():
                        idx = int(k)
                        md[idx] = {
                            'source': tuple(v['source']),
                            'target': tuple(v['target']),
                        }
                    self.state.markers = md
                    try:
                        self.state.markers_changed.emit()
                    except Exception as e:
                        print(f"[Tab0] markers_changed emit failed: {e}")
                if "selected_region_ids" in data:
                    self.state.selected_region_ids = [
                        int(x) for x in data["selected_region_ids"]
                    ]
                    self.state.regions_changed.emit()
            else:
                if affine_file.exists():
                    with open(affine_file, 'r') as f:
                        data = json.load(f)
                    from ..models.project_state import AffineParams
                    self.state.affine = AffineParams.from_dict(data)
                    try:
                        self.state.affine_changed.emit()
                    except Exception as e:
                        print(f"[Tab0] affine_changed emit failed: {e}")
        except Exception as e:
            self._log(f"Auto-load params/markers failed: {e}")

    def _reload_saved_params_markers(self):
        """Explicit UI action: reload sidecar files next to the Input file.

        Looks for `<input_stem>_markers.json` (preferred) or
        `<input_stem>_affine.json` and applies them to state.
        """
        if not self.state.input_path:
            self._log("No input file set — load Input first.")
            return
        try:
            import json
            inp_path = Path(self.state.input_path)
            markers_file = inp_path.with_name(f"{inp_path.stem}_markers.json")
            affine_file = inp_path.with_name(f"{inp_path.stem}_affine.json")
            if markers_file.exists():
                with open(markers_file, 'r') as f:
                    data = json.load(f)
                if 'affine' in data:
                    from ..models.project_state import AffineParams
                    self.state.affine = AffineParams.from_dict(data['affine'])
                    try:
                        self.state.affine_changed.emit()
                    except Exception as e:
                        self._log(f"affine_changed emit failed: {e}")
                if 'markers' in data:
                    md = {}
                    for k, v in data['markers'].items():
                        idx = int(k)
                        md[idx] = {
                            'source': tuple(v['source']),
                            'target': tuple(v['target']),
                        }
                    self.state.markers = md
                    try:
                        self.state.markers_changed.emit()
                    except Exception as e:
                        self._log(f"markers_changed emit failed: {e}")
                if "selected_region_ids" in data:
                    self.state.selected_region_ids = [
                        int(x) for x in data["selected_region_ids"]
                    ]
                    self.state.regions_changed.emit()
                self._log(f"Reloaded params/markers from {markers_file.name}")
                return
            if affine_file.exists():
                with open(affine_file, 'r') as f:
                    data = json.load(f)
                from ..models.project_state import AffineParams
                self.state.affine = AffineParams.from_dict(data)
                try:
                    self.state.affine_changed.emit()
                except Exception as e:
                    self._log(f"affine_changed emit failed: {e}")
                self._log(f"Reloaded affine from {affine_file.name}")
                return
            self._log("No sidecar affine/markers files found next to Input.")
        except Exception as e:
            self._log(f"Error reloading params/markers: {e}")

    def load_from_paths(self, target_path: str = None, input_path: str = None):
        """Load target/input from file paths (for CLI usage)."""
        if target_path:
            p = Path(target_path)
            if p.exists():
                self._do_load_target(p)
            else:
                self._log(f"ERROR: target not found: {p}")
        if input_path:
            p = Path(input_path)
            if p.exists():
                self._do_load_input(p)
            else:
                self._log(f"ERROR: input not found: {p}")
        # Auto-create composite when both images are ready
        if self.state.target_image is not None and self.state.input_image is not None:
            self._create_composite()

    # ------------------------------------------------------------------
    def _create_composite(self):
        QCoreApplication.instance().setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            self._create_composite_impl()
        finally:
            QCoreApplication.instance().restoreOverrideCursor()

    def _create_composite_impl(self):
        if self.state.target_image is None or self.state.input_image is None:
            self._log("ERROR: load both Target and Input first.")
            return

        t_img = self.state.target_image
        i_img = self.state.input_image
        t_meta = self.state.target_meta
        i_meta = self.state.input_meta

        # 1. Find closest Z slice in Input to Target Z (absolute coords) ---
        t_z = float(t_meta.get("stage_z_um") or 0.0)
        self.state.target_z_um = t_z
        z_pos = i_meta.get("z_positions_um")  # absolute stage Z per slice
        if z_pos is not None and len(z_pos) > 0:
            self.state.has_z_metadata = True
            dists = [abs(z - t_z) for z in z_pos]
            best_z = int(np.argmin(dists))
            matched_z = z_pos[best_z]
            z_top = min(z_pos)
            z_bottom = max(z_pos)
            ref_z = t_z

            # Store absolute Z values and distances
            self.state.input_z_index = best_z
            self.state.matched_z_um = matched_z
            self.state.z_ref_um = ref_z
            self.state.z_top_um = z_top
            self.state.z_bottom_um = z_bottom
            self.state.dist_to_top_um = z_top - ref_z      # negative (above)
            self.state.dist_to_bottom_um = z_bottom - ref_z  # positive (below)

            self._log(f"Target Z (abs) = {t_z:.2f} µm")
            self._log(f"Matched Input Z[{best_z}] = {matched_z:.2f} µm  "
                      f"(delta = {matched_z - t_z:.2f} µm)")
            if t_z < z_top or t_z > z_bottom:
                edge = z_top if t_z < z_top else z_bottom
                self._log(
                    f"WARNING: Target Z is outside input range "
                    f"(outside by {abs(t_z - edge):.2f} µm)."
                )
            self._log(f"Input Z range: {z_top:.2f} .. {z_bottom:.2f} µm")
            self._log(f"Distance from reference(Target Z): "
                      f"top={self.state.dist_to_top_um:.2f} µm, "
                      f"bottom={self.state.dist_to_bottom_um:.2f} µm")
        else:
            self.state.has_z_metadata = False
            best_z = i_img.shape[0] // 2
            self.state.input_z_index = best_z
            self.state.z_ref_um = 0.0
            self.state.matched_z_um = 0.0
            self.state.z_top_um = 0.0
            self.state.z_bottom_um = 0.0
            self.state.dist_to_top_um = 0.0
            self.state.dist_to_bottom_um = 0.0
            self._log(f"No Z metadata; using middle slice {best_z}")
        i_slice = i_img[best_z]

        # 2. Compute pixel offset & scale -----------------
        # Stage position convention (Nikon ND2):
        #   Stage coordinates represent the center of FOV.
        #   In the stored image, row 0 corresponds to the minimum
        #   physical Y (bottom of FOV).  Increasing row = increasing stage Y.
        #   Stage X → image column (same direction).
        #   Stage Y → image row   (SAME direction — NO inversion needed).
        t_px = t_meta.get("pixel_size_um") or {}
        i_px = i_meta.get("pixel_size_um") or {}
        t_ps = t_px.get("x", 1.0) or 1.0
        i_ps = i_px.get("x", 1.0) or 1.0
        scale = i_ps / t_ps  # input pixel → target pixel ratio
        self.state.input_scale = scale

        # Resample input slice to target pixel size
        new_w = max(1, int(i_slice.shape[1] * scale))
        new_h = max(1, int(i_slice.shape[0] * scale))
        i_resampled = cv2.resize(i_slice, (new_w, new_h),
                                  interpolation=cv2.INTER_LINEAR)

        # Stage coordinates (µm) – both refer to FOV centers
        t_sx = t_meta.get("stage_x_um") or 0.0
        t_sy = t_meta.get("stage_y_um") or 0.0
        i_sx = i_meta.get("stage_x_um") or 0.0
        i_sy = i_meta.get("stage_y_um") or 0.0

        # Use experiment_xy if available (more reliable for Z-stacks)
        exp_xy = i_meta.get("experiment_xy")
        if exp_xy:
            i_sx = exp_xy["x"]
            i_sy = exp_xy["y"]

        th, tw = t_img.shape[:2]

        # Physical displacement from target center to input center (µm)
        dx_um = i_sx - t_sx
        dy_um = i_sy - t_sy

        # Convert to target pixel displacement
        # Stage X → column: same direction
        # Stage Y → row: same direction (no inversion for Nikon ND2)
        dx_px = dx_um / t_ps
        dy_px = dy_um / t_ps

        # Input center position on target canvas (pixels)
        input_center_col = tw / 2.0 + dx_px
        input_center_row = th / 2.0 + dy_px

        # Input top-left corner on target canvas
        off_col = input_center_col - new_w / 2.0
        off_row = input_center_row - new_h / 2.0

        # Check if input overlaps target at all
        overlap_ok = (off_col + new_w > 0 and off_col < tw and
                      off_row + new_h > 0 and off_row < th)

        if not overlap_ok:
            self._log(f"WARNING: Input does not overlap Target in XY!")
            self._log(f"  Stage delta: dx={dx_um:.0f} dy={dy_um:.0f} µm")
            self._log(f"  Input center on target: col={input_center_col:.0f}, "
                      f"row={input_center_row:.0f}")
            self._log(f"  Falling back to centered placement")
            # Center the input on the target
            off_col = (tw - new_w) / 2.0
            off_row = (th - new_h) / 2.0

        self.state.input_offset_px = (off_row, off_col)  # (row, col)
        self._log(f"Pixel size target={t_ps:.4f} input={i_ps:.4f} scale={scale:.4f}")
        self._log(f"Stage delta: dx={dx_um:.1f} dy={dy_um:.1f} µm")
        self._log(f"Input placement: center=({input_center_col:.0f},{input_center_row:.0f}), "
                  f"top-left=({off_col:.0f},{off_row:.0f})")

        # 3. Build RGB composite ---------------------------
        composite = np.zeros((th, tw, 3), dtype=np.uint8)
        composite[:, :, 0] = t_img  # Red = Target

        r0 = int(round(off_row))
        c0 = int(round(off_col))
        r1 = min(r0 + new_h, th)
        c1 = min(c0 + new_w, tw)
        ir0 = max(0, -r0)
        ic0 = max(0, -c0)
        r0c = max(0, r0)
        c0c = max(0, c0)
        ih = r1 - r0c
        iw = c1 - c0c
        if ih > 0 and iw > 0:
            composite[r0c:r1, c0c:c1, 1] = i_resampled[ir0:ir0 + ih, ic0:ic0 + iw]  # Green = Input

        self.state.composite_rgb = composite

        # 5. Grayscale composite ---------------------------
        gray = cv2.cvtColor(composite, cv2.COLOR_RGB2GRAY)
        self.state.composite_gray = gray

        # 6. Input mask (binary) ---------------------------
        mask = np.zeros((th, tw), dtype=bool)
        if ih > 0 and iw > 0:
            patch = i_resampled[ir0:ir0 + ih, ic0:ic0 + iw]
            mask[r0c:r1, c0c:c1] = patch > 0
        self.state.input_mask = mask

        self._log(f"Composite ready: {composite.shape}")
        self.state.composite_changed.emit()
        self._show_layers()

    # ------------------------------------------------------------------
    def _show_layers(self):
        """Display composite + mask in Napari."""
        # Remove old layers
        for name in ["Composite", "Input Mask"]:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

        if self.state.composite_rgb is not None:
            self.viewer.add_image(
                self.state.composite_rgb,
                name="Composite",
                rgb=True,
            )
        if self.state.input_mask is not None:
            self.viewer.add_labels(
                self.state.input_mask.astype(np.int32),
                name="Input Mask",
                opacity=0.3,
            )

    def activate(self):
        self._show_layers()

    def deactivate(self):
        for name in ["Input Mask"]:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def _save_project(self):
        default = "project.quickatlas"
        if self.state.input_path:
            default = str(Path(self.state.input_path).with_suffix(".quickatlas"))
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project", default, "QuickAtlas Project (*.quickatlas);;JSON (*.json)"
        )
        if not path:
            return
        tab4_prefs = {}
        tab5_prefs = {}
        ui_prefs = {"channel": self.sb_channel.value(), "clahe": self.chk_clahe.isChecked()}
        if self._app is not None:
            tab4_prefs = self._app.tab4.get_tab_prefs()
            tab5_prefs = self._app.tab5.get_tab_prefs()
        try:
            save_project(
                Path(path),
                self.state,
                tab4_prefs=tab4_prefs,
                tab5_prefs=tab5_prefs,
                ui_prefs=ui_prefs,
            )
            self._log(f"Project saved: {path}")
        except OSError as e:
            self._log(f"Project save failed: {e}")

    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "QuickAtlas Project (*.quickatlas *.json)"
        )
        if not path:
            return
        self.load_project_path(path)

    def load_project_path(self, path: str) -> None:
        """Load a .quickatlas project file and restore images + tab prefs."""
        try:
            data = load_project_file(Path(path))
            loaded = apply_project_to_state(self.state, data)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            self._log(f"Project load failed: {e}")
            return

        ui = loaded.get("ui") or {}
        if "channel" in ui:
            self.sb_channel.setValue(int(ui["channel"]))
        if "clahe" in ui:
            self.chk_clahe.setChecked(bool(ui["clahe"]))

        tp = loaded.get("target_path")
        ip = loaded.get("input_path")
        if tp and Path(tp).exists():
            self._do_load_target(Path(tp))
        elif tp:
            self._log(f"Target not found: {tp}")
        if ip and Path(ip).exists():
            self._do_load_input(Path(ip))
        elif ip:
            self._log(f"Input not found: {ip}")

        if self.state.target_image is not None and self.state.input_image is not None:
            self._create_composite()

        self.state.affine_changed.emit()
        self.state.markers_changed.emit()
        self.state.regions_changed.emit()

        if self._app is not None:
            self._app.tab4.apply_tab_prefs(loaded.get("tab4") or {})
            self._app.tab5.apply_tab_prefs(loaded.get("tab5") or {})

        self._log(f"Project loaded: {path}")

    # ------------------------------------------------------------------
    def _log(self, msg: str):
        self.info.append(msg)

    def _log_meta(self, label: str, meta: dict):
        px = meta.get("pixel_size_um") or {}
        dims = meta.get("dim_order", [])
        nz = meta.get("n_z", 1)
        nc = meta.get("n_channels", 1)
        self._log(f"  dims: {dims}, Z={nz}, C={nc}")
        self._log(f"  pixel_size: x={px.get('x')}, y={px.get('y')}, z={px.get('z')}")
        self._log(f"  stage (frame0): x={meta.get('stage_x_um')}, "
                  f"y={meta.get('stage_y_um')}, z={meta.get('stage_z_um')}")
        exp_xy = meta.get("experiment_xy")
        if exp_xy:
            self._log(f"  experiment XY: x={exp_xy['x']}, y={exp_xy['y']}, z={exp_xy['z']}")
        zp = meta.get("z_positions_um")
        zp_rel = meta.get("z_positions_rel_um")
        z_step = meta.get("z_step_um")
        z_cal = meta.get("z_calibrated", False)
        z_method = meta.get("z_method", "unknown")
        if zp:
            cal_str = "calibrated" if z_cal else "NOT calibrated"
            self._log(f"  z_abs: [{zp[0]:.2f} .. {zp[-1]:.2f}] µm "
                      f"({len(zp)} slices, step={z_step} µm)")
            if zp_rel:
                self._log(f"  z_rel: [{zp_rel[0]:.2f} .. {zp_rel[-1]:.2f}] µm "
                          f"(from home)")
            self._log(f"  z_method: {z_method} ({cal_str})")
        else:
            self._log(f"  z_positions: none (single slice)")
