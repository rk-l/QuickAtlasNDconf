"""Image I/O — ND2 loading with metadata extraction."""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any

try:
    import nd2
    ND2_OK = True
except ImportError:
    ND2_OK = False


class ImageIO:

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @staticmethod
    def load_nd2(path: Path, channel: int = 0) -> np.ndarray:
        """Load nd2 -> numpy.  Returns 2D (H,W) or 3D (Z,H,W) uint8.

        Dimension-aware: uses f.sizes to correctly handle multi-dimensional
        ND2 files (T, Z, C, S, Y, X in any combination).

        Parameters
        ----------
        channel : int
            Channel index to extract when the file has multiple channels.
            0-based. If out of range, falls back to 0 with a warning.
        """
        if not ND2_OK:
            raise ImportError("nd2 library not available. Install with: pip install nd2")
        with nd2.ND2File(str(path)) as f:
            sizes = dict(f.sizes)  # e.g. {'T':5, 'Z':142, 'C':2, 'Y':1024, 'X':1024}
            dim_names = list(f.sizes.keys())
            arr = np.asarray(f.asarray())
            print(f"[IO] ND2 dimensions: {sizes}, raw shape={arr.shape}")

            # --- Remove Time axis (take first timepoint) ---
            if 'T' in dim_names:
                t_ax = dim_names.index('T')
                arr = np.take(arr, 0, axis=t_ax)
                dim_names.pop(t_ax)
                print(f"[IO]   dropped T axis -> shape={arr.shape}")

            # --- Remove Series/Position axis (take first) ---
            if 'S' in dim_names:
                s_ax = dim_names.index('S')
                arr = np.take(arr, 0, axis=s_ax)
                dim_names.pop(s_ax)
                print(f"[IO]   dropped S axis -> shape={arr.shape}")

            # --- Handle Channel axis ---
            if 'C' in dim_names:
                c_ax = dim_names.index('C')
                nc = arr.shape[c_ax]
                if nc == 1:
                    arr = np.squeeze(arr, axis=c_ax)
                else:
                    ch = channel if channel < nc else 0
                    if ch != channel:
                        print(f"[IO]   channel {channel} out of range (nc={nc}), using ch0")
                    arr = np.take(arr, ch, axis=c_ax)
                    print(f"[IO]   {nc} channels -> took ch{ch}")
                dim_names = [d for d in dim_names if d != 'C']
                print(f"[IO]   after C handling -> shape={arr.shape}")

            # Safety: remove any remaining unexpected dimensions
            while arr.ndim > 3:
                arr = arr[0]

        arr = ImageIO._to_uint8(arr)
        print(f"[IO] loaded {path.name}: final shape={arr.shape} dtype={arr.dtype}")
        return arr

    @staticmethod
    def load_image(path: Path, channel: int = 0) -> np.ndarray:
        """Load image from various formats."""
        ext = path.suffix.lower()
        if ext == ".nd2":
            return ImageIO.load_nd2(path, channel=channel)
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read {path}")
        return img

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    @staticmethod
    def extract_nd2_metadata(path: Path) -> Dict[str, Any]:
        """
        Extract comprehensive metadata from an ND2 file, with robust Z
        coordinate determination for both 2D and 3D (Z-stack) files.

        Z coordinate strategy (tried in order):
          1. events(orient='list') — per-frame recorded Z (most accurate)
          2. Per-frame frame_metadata() Z probing — detect if Z varies per frame
          3. experiment ZStackLoop params (stepUm, homeIndex, bottomToTop)
          4. Volume.axesCalibration[2] (only if axesCalibrated[2] is True)
          5. voxel_size().z (with calibration flag warning)
          6. Fallback: stage_z + i * 1.0 µm

        Returns dict with keys:
          pixel_size_um : {x, y, z} in µm (z may be default)
          stage_x_um, stage_y_um, stage_z_um : stage position of frame 0
          z_positions_um : list of absolute Z positions per slice (µm)
          z_step_um : step between Z slices (µm)
          z_calibrated : bool — whether Z info came from a reliable source
          z_method : str — which method determined Z
          n_z : number of Z slices
          n_channels : number of channels
          dim_order : list of dimension names from ND2
        """
        meta: Dict[str, Any] = {
            "pixel_size_um": None,
            "stage_x_um": None,
            "stage_y_um": None,
            "stage_z_um": None,
            "z_positions_um": None,       # absolute stage Z per slice
            "z_positions_rel_um": None,    # relative Z from home (Z-Series)
            "z_step_um": None,
            "z_calibrated": False,
            "z_method": "none",
            "n_z": 1,
            "n_channels": 1,
            "dim_order": [],
            "xy_stage_positions": None,    # per-frame (x,y) if available
            "experiment_xy": None,         # XYPosLoop stage position
        }
        if not ND2_OK:
            return meta
        try:
            with nd2.ND2File(str(path)) as f:
                sizes = dict(f.sizes)
                meta["dim_order"] = list(f.sizes.keys())
                print(f"[IO] ND2 sizes: {sizes}")

                # --- voxel_size (always available) ---
                vs = f.voxel_size()
                if vs:
                    meta["pixel_size_um"] = {"x": vs.x, "y": vs.y, "z": vs.z}

                # --- Z and C counts ---
                nz = sizes.get("Z", sizes.get("z", 1))
                nc = sizes.get("C", sizes.get("c", 1))
                meta["n_z"] = nz
                meta["n_channels"] = nc

                # --- total frame count (product of all non-XY dims) ---
                n_frames = 1
                for k, v in sizes.items():
                    if k.upper() not in ("X", "Y"):
                        n_frames *= v

                # --- stage position from frame 0 ---
                stage_z = 0.0
                try:
                    fm = f.frame_metadata(0)
                    if fm and hasattr(fm, "channels") and fm.channels:
                        ch0 = fm.channels[0]
                        if hasattr(ch0, "position") and ch0.position:
                            sp = ch0.position.stagePositionUm
                            if sp:
                                meta["stage_x_um"] = sp.x
                                meta["stage_y_um"] = sp.y
                                meta["stage_z_um"] = sp.z
                                stage_z = sp.z if sp.z is not None else 0.0
                except Exception:
                    pass

                if nz <= 1:
                    meta["z_method"] = "single_slice"
                    # Still capture experiment XY if available
                    try:
                        exp = f.experiment
                        if exp:
                            for loop in exp:
                                if getattr(loop, "type", "") == "XYPosLoop":
                                    pts = getattr(loop.parameters, "points", [])
                                    if pts:
                                        sp = pts[0].stagePositionUm
                                        meta["experiment_xy"] = {
                                            "x": sp.x, "y": sp.y, "z": sp.z
                                        }
                                    break
                    except Exception:
                        pass
                    return meta

                # ==========================================================
                # Capture experiment XYPosLoop stage position (independent)
                # ==========================================================
                try:
                    exp = f.experiment
                    if exp:
                        for loop in exp:
                            if getattr(loop, "type", "") == "XYPosLoop":
                                pts = getattr(loop.parameters, "points", [])
                                if pts:
                                    sp = pts[0].stagePositionUm
                                    meta["experiment_xy"] = {
                                        "x": sp.x, "y": sp.y, "z": sp.z
                                    }
                                break
                except Exception:
                    pass

                # ==========================================================
                # Z coordinate determination — try methods in priority order
                # ==========================================================
                z_positions = None
                z_step = None

                # ---- Method 1: events() recorded data ----
                # Contains actual per-frame data recorded during acquisition.
                # Priority: absolute Z columns > relative Z-Series
                #   'Z Coord [µm]' or '<device> [µm]' = absolute stage Z
                #   'Z-Series' = relative Z from home position
                try:
                    ev = f.events(orient='list')
                    if isinstance(ev, dict):
                        import math
                        ev_keys = list(ev.keys())

                        # --- Capture per-frame X/Y stage coords ---
                        for k in ev_keys:
                            kl = k.lower()
                            if 'x coord' in kl:
                                xvals = ev[k]
                                ykey = None
                                for k2 in ev_keys:
                                    if 'y coord' in k2.lower():
                                        ykey = k2
                                        break
                                if ykey and len(xvals) >= nz and len(ev[ykey]) >= nz:
                                    meta["xy_stage_positions"] = [
                                        (float(xvals[i]), float(ev[ykey][i]))
                                        for i in range(nz)
                                    ]
                                break

                        # --- Find best Z column ---
                        # Priority 1: 'Z Coord [µm]' (absolute stage Z)
                        # Priority 2: device-specific column e.g. 'Prior Z Drive [µm]'
                        # Priority 3: 'Z-Series' (relative)
                        abs_z_col = None
                        device_z_col = None
                        rel_z_col = None
                        for k in ev_keys:
                            kl = k.lower()
                            if 'z coord' in kl:
                                abs_z_col = k
                            elif 'drive' in kl or 'piezo' in kl or 'motor' in kl:
                                if 'µm' in k or 'um' in k.lower():
                                    device_z_col = k
                            elif 'z-series' in kl or 'z position' in kl:
                                rel_z_col = k

                        # Helper: extract Z values from a column
                        def _extract_z(col_name):
                            raw = ev[col_name]
                            clean = []
                            for v in raw[:nz]:
                                fv = float(v)
                                if not math.isnan(fv):
                                    clean.append(fv)
                            if len(clean) != nz:
                                return None, None
                            diffs = [clean[i+1] - clean[i] for i in range(len(clean)-1)]
                            if not diffs:
                                return clean, 0.0
                            if all(d > 0 for d in diffs):
                                step = sum(diffs) / len(diffs)
                            elif all(d < 0 for d in diffs):
                                step = abs(sum(diffs) / len(diffs))
                            elif diffs[0] != 0:
                                step = abs(diffs[0])
                            else:
                                return None, None
                            return clean, step

                        # Try absolute Z first
                        best_col = abs_z_col or device_z_col
                        if best_col and len(ev[best_col]) >= nz:
                            zvals, zstep = _extract_z(best_col)
                            if zvals and zstep and zstep > 0:
                                z_positions = zvals
                                z_step = zstep
                                meta["z_calibrated"] = True
                                meta["z_method"] = f"events('{best_col}') [absolute]"
                                print(f"[IO] Z from events '{best_col}' (absolute): "
                                      f"[{z_positions[0]:.2f}..{z_positions[-1]:.2f}], "
                                      f"step={z_step:.3f} µm")

                        # Also capture relative Z-Series if available
                        if rel_z_col and len(ev[rel_z_col]) >= nz:
                            rvals, rstep = _extract_z(rel_z_col)
                            if rvals:
                                meta["z_positions_rel_um"] = rvals
                                if z_positions is None and rstep and rstep > 0:
                                    # Use relative as primary if no absolute found
                                    z_positions = rvals
                                    z_step = rstep
                                    meta["z_calibrated"] = True
                                    meta["z_method"] = f"events('{rel_z_col}') [relative]"
                                    print(f"[IO] Z from events '{rel_z_col}' (relative): "
                                          f"[{z_positions[0]:.2f}..{z_positions[-1]:.2f}], "
                                          f"step={z_step:.3f} µm")
                except Exception:
                    pass

                # ---- Method 2: Per-frame frame_metadata Z probing ----
                # Check if stagePositionUm.z actually changes per Z frame.
                # For some microscopes, the stage Z is updated per Z slice.
                # For multi-dimensional files, we probe only Z frames
                # (skipping C/T variations).
                if z_positions is None:
                    try:
                        # Determine frame stride for Z axis:
                        # Frames are indexed in the order of loop nesting.
                        # We need to figure out which frames correspond to
                        # consecutive Z slices.
                        # Strategy: probe frame 0 and frame <stride>
                        # where stride = product of inner-loop sizes after Z.
                        dim_names = list(f.sizes.keys())
                        dim_upper = [d.upper() for d in dim_names]
                        z_stride = 1
                        if 'Z' in dim_upper:
                            z_idx = dim_upper.index('Z')
                            # frames after Z vary faster (inner loops)
                            for j in range(z_idx + 1, len(dim_upper)):
                                d = dim_upper[j]
                                if d not in ('X', 'Y'):
                                    z_stride *= sizes[dim_names[j]]

                        # Probe first two Z frames
                        def _get_frame_z(frame_idx):
                            try:
                                fm = f.frame_metadata(frame_idx)
                                if fm and fm.channels:
                                    sp = fm.channels[0].position.stagePositionUm
                                    return sp.z if sp else None
                            except Exception:
                                return None
                            return None

                        z0 = _get_frame_z(0)
                        z1 = _get_frame_z(z_stride)
                        if z0 is not None and z1 is not None and abs(z1 - z0) > 1e-6:
                            # Z actually changes per frame → read all nz positions
                            z_positions = []
                            for i in range(nz):
                                zv = _get_frame_z(i * z_stride)
                                if zv is not None:
                                    z_positions.append(zv)
                                else:
                                    break
                            if len(z_positions) == nz:
                                z_step = abs(z_positions[1] - z_positions[0]) if nz > 1 else 0
                                meta["z_calibrated"] = True
                                meta["z_method"] = "per-frame stagePositionUm.z"
                                print(f"[IO] Z from per-frame metadata: "
                                      f"[{z_positions[0]:.1f}..{z_positions[-1]:.1f}], "
                                      f"step={z_step:.3f} µm, stride={z_stride}")
                            else:
                                z_positions = None
                    except Exception:
                        pass

                # ---- Method 3: experiment ZStackLoop ----
                if z_positions is None:
                    try:
                        exp = f.experiment
                        if exp:
                            for loop in exp:
                                loop_type = getattr(loop, "type", "")
                                if loop_type == "ZStackLoop" or "z" in str(loop_type).lower():
                                    p = loop.parameters
                                    step_um = getattr(p, "stepUm", None)
                                    home_idx = getattr(p, "homeIndex", 0) or 0
                                    bottom_to_top = getattr(p, "bottomToTop", True)
                                    if step_um and step_um > 0:
                                        z_step = step_um
                                        if bottom_to_top:
                                            z_positions = [
                                                stage_z + (i - home_idx) * z_step
                                                for i in range(nz)
                                            ]
                                        else:
                                            z_positions = [
                                                stage_z - (i - home_idx) * z_step
                                                for i in range(nz)
                                            ]
                                        meta["z_calibrated"] = True
                                        meta["z_method"] = "ZStackLoop"
                                        print(f"[IO] Z from ZStackLoop: step={z_step} µm, "
                                              f"home={home_idx}, bottomToTop={bottom_to_top}, "
                                              f"[{z_positions[0]:.1f}..{z_positions[-1]:.1f}]")
                                    break
                    except Exception:
                        pass

                # ---- Method 4: Volume.axesCalibration[2] (calibrated only) ----
                if z_positions is None:
                    try:
                        md = f.metadata
                        if md and md.channels:
                            vol = md.channels[0].volume
                            if vol:
                                z_cal_flag = vol.axesCalibrated[2] if vol.axesCalibrated else False
                                z_cal_val = vol.axesCalibration[2] if vol.axesCalibration else None
                                if z_cal_flag and z_cal_val and z_cal_val > 0:
                                    z_step = z_cal_val
                                    z_positions = [
                                        stage_z + i * z_step for i in range(nz)
                                    ]
                                    meta["z_calibrated"] = True
                                    meta["z_method"] = "Volume.axesCalibration"
                                    print(f"[IO] Z from Volume.axesCalibration: "
                                          f"step={z_step} µm (calibrated)")
                    except Exception:
                        pass

                # ---- Method 5: voxel_size().z (may be unreliable) ----
                if z_positions is None:
                    if vs and vs.z and vs.z > 0:
                        z_cal_flag = False
                        try:
                            md = f.metadata
                            if md and md.channels:
                                vol = md.channels[0].volume
                                if vol and vol.axesCalibrated:
                                    z_cal_flag = vol.axesCalibrated[2]
                        except Exception:
                            pass

                        z_step = vs.z
                        z_positions = [stage_z + i * z_step for i in range(nz)]
                        meta["z_calibrated"] = z_cal_flag
                        meta["z_method"] = "voxel_size" + (" (calibrated)" if z_cal_flag else " (uncalibrated)")
                        if z_cal_flag:
                            print(f"[IO] Z from voxel_size: step={z_step} µm (calibrated)")
                        else:
                            print(f"[IO] Z from voxel_size: step={z_step} µm "
                                  f"(WARNING: NOT calibrated, may be default)")

                # ---- Method 6: fallback ----
                if z_positions is None:
                    z_step = 1.0
                    z_positions = [stage_z + i * z_step for i in range(nz)]
                    meta["z_calibrated"] = False
                    meta["z_method"] = "fallback (1.0 µm)"
                    print(f"[IO] Z FALLBACK: step=1.0 µm (no Z metadata found)")

                meta["z_positions_um"] = z_positions
                meta["z_step_um"] = z_step

        except Exception as e:
            print(f"[IO] metadata warning: {e}")
        return meta

    # ------------------------------------------------------------------
    @staticmethod
    def _to_uint8(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr
        lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            return ((arr - lo) / (hi - lo) * 255).astype(np.uint8)
        return np.zeros_like(arr, dtype=np.uint8)

    @staticmethod
    def enhance_clahe(img: np.ndarray, clip: float = 2.0) -> np.ndarray:
        """Apply CLAHE contrast enhancement to a 2D uint8 image."""
        if img.ndim != 2:
            return img
        if img.dtype != np.uint8:
            img = ImageIO._to_uint8(img)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        return clahe.apply(img)
