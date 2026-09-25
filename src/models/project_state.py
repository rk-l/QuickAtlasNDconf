"""
Central project state — shared data between all tabs.
Uses Qt signals to notify UI of changes.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from qtpy.QtCore import QObject, Signal


@dataclass
class AffineParams:
    """3D slice extraction + 2D placement parameters."""
    # 3D position in atlas voxel space
    pos_x: float = 228.0
    pos_y: float = 160.0
    pos_z: float = 220.0
    # Euler rotations (degrees)
    rot_x: float = 0.0
    rot_y: float = 0.0
    rot_z: float = 0.0
    # Atlas slice scale (voxels per output pixel)
    scale_x: float = 1.0
    scale_y: float = 1.0
    # 2D offset on composite (pixels)
    offset_x: float = 0.0
    offset_y: float = 0.0
    # Display scale: atlas_pixel → composite_pixel
    display_scale: float = 1.0

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: dict) -> AffineParams:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class ProjectState(QObject):
    """Observable singleton holding all shared data."""

    # Signals
    composite_changed = Signal()
    atlas_slice_changed = Signal()
    warp_changed = Signal()
    affine_changed = Signal()
    markers_changed = Signal()
    regions_changed = Signal()
    overlap_changed = Signal()
    volume_stale_changed = Signal()

    def __init__(self):
        super().__init__()
        # --- Tab 0 ---
        self.target_image: Optional[np.ndarray] = None   # 2D uint8 (H, W)
        self.input_image: Optional[np.ndarray] = None     # 3D uint8 (Z, H, W)
        self.target_meta: dict = {}
        self.input_meta: dict = {}
        self.target_path: Optional[str] = None
        self.input_path: Optional[str] = None
        self.ccf_path: Optional[str] = None
        self.composite_rgb: Optional[np.ndarray] = None   # (H, W, 3) uint8
        self.composite_gray: Optional[np.ndarray] = None  # (H, W) uint8
        self.input_mask: Optional[np.ndarray] = None      # (H, W) bool
        self.input_z_index: int = 0                       # slice of Input closest to Target Z
        self.input_offset_px: Tuple[float, float] = (0.0, 0.0)  # (row, col) offset in composite
        self.input_scale: float = 1.0                     # input→target pixel rescale factor

        # Z distance info (absolute stage µm) — set by _create_composite
        self.target_z_um: float = 0.0        # absolute Z of Target image
        self.z_ref_um: float = 0.0           # absolute Z reference for atlas↔input mapping
        self.matched_z_um: float = 0.0       # absolute Z of matched Input slice
        self.z_top_um: float = 0.0           # absolute Z of topmost Input slice (smallest Z)
        self.z_bottom_um: float = 0.0        # absolute Z of bottommost Input slice (largest Z)
        self.dist_to_top_um: float = 0.0     # reference → top (negative = above)
        self.dist_to_bottom_um: float = 0.0  # reference → bottom (positive = below)
        self.has_z_metadata: bool = False    # True when input z_positions_um is trustworthy

        # --- Tab 1 ---
        from .atlas import Atlas
        self.atlas = Atlas(resolution_um=25.0)
        self.affine = AffineParams()
        self.atlas_template_slice: Optional[np.ndarray] = None  # 2D float
        self.atlas_annot_slice: Optional[np.ndarray] = None     # 2D int32
        self.atlas_overlay_rgb: Optional[np.ndarray] = None     # (H,W,3) bilinear display
        # Optional precomputed region meshes (polygon pipeline)
        self.region_meshes = None  # RegionMeshStore | None

        # --- Tab 2 ---
        self.markers: Dict[int, Dict[str, Tuple[float, float]]] = {}
        self.warped_template: Optional[np.ndarray] = None
        self.warped_annotation: Optional[np.ndarray] = None

        # --- Tab 3 ---
        self.selected_region_ids: List[int] = []
        self.region_mask: Optional[np.ndarray] = None    # (H, W) bool

        # --- Tab 4 (Volume) ---
        self.volume_annotation: Optional[np.ndarray] = None  # (Nz, H, W) int32
        self.volume_z_start_vox: float = 0.0
        self.volume_z_end_vox: float = 0.0
        self.volume_z_mid_vox: float = 0.0
        self.volume_z_is_preview: bool = False
        self.volume_stale: bool = False
        self.volume_stale_reason: str = ""
        # Legacy aliases (kept for compatibility)
        self.volume_z_top_um: float = 0.0
        self.volume_z_bot_um: float = 0.0

        # --- Tab 5 (Overlap) ---
        self.overlap_mask: Optional[np.ndarray] = None   # (H, W) bool
        self.cropped_input: Optional[np.ndarray] = None  # cropped region
        self.overlay_npz_stale: bool = False
        self.overlay_npz_path: Optional[str] = None

        # --- Tab 6 (PVcount) ---
        self.pvcount_counts: Optional[Dict[int, int]] = None

    def mark_volume_stale(self, reason: str = "") -> None:
        """Mark 3D volume as outdated (affine/markers/regions changed)."""
        if self.volume_annotation is None and not self.volume_stale:
            return
        self.volume_stale = True
        self.volume_stale_reason = reason
        self.volume_stale_changed.emit()

    def clear_volume_stale(self) -> None:
        self.volume_stale = False
        self.volume_stale_reason = ""
        self.volume_stale_changed.emit()

    def mark_overlay_npz_stale(self) -> None:
        self.overlay_npz_stale = True

    def clear_overlay_npz_stale(self, path: Optional[str] = None) -> None:
        self.overlay_npz_stale = False
        if path:
            self.overlay_npz_path = path
