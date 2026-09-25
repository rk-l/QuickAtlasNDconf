"""Precomputed CCF region surface meshes (polygon asset pipeline).

Asset format (``.npz``), same voxel frame as ``Atlas.annotation`` (Y already flipped)::

    resolution_um : float
    volume_shape  : (3,) int64  — (Z, Y, X)
    y_flipped     : int8 (=1)
    region_ids    : (N,) int32
    vert_offsets  : (N+1,) int64
    face_offsets  : (N+1,) int64
    vertices      : (V, 3) float32  — (z, y, x) atlas voxels
    faces         : (F, 3) int32    — indices into *vertices*
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RegionMeshStore:
    resolution_um: float
    volume_shape: Tuple[int, int, int]
    region_ids: np.ndarray
    vert_offsets: np.ndarray
    face_offsets: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    _id_to_index: Dict[int, int]

    @classmethod
    def load(cls, path: Path | str) -> "RegionMeshStore":
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        region_ids = np.asarray(data["region_ids"], dtype=np.int32)
        store = cls(
            resolution_um=float(np.asarray(data["resolution_um"]).reshape(())),
            volume_shape=tuple(int(x) for x in np.asarray(data["volume_shape"]).tolist()),
            region_ids=region_ids,
            vert_offsets=np.asarray(data["vert_offsets"], dtype=np.int64),
            face_offsets=np.asarray(data["face_offsets"], dtype=np.int64),
            vertices=np.asarray(data["vertices"], dtype=np.float32),
            faces=np.asarray(data["faces"], dtype=np.int32),
            _id_to_index={int(rid): i for i, rid in enumerate(region_ids.tolist())},
        )
        return store

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            resolution_um=np.float64(self.resolution_um),
            volume_shape=np.asarray(self.volume_shape, dtype=np.int64),
            y_flipped=np.int8(1),
            region_ids=self.region_ids.astype(np.int32),
            vert_offsets=self.vert_offsets.astype(np.int64),
            face_offsets=self.face_offsets.astype(np.int64),
            vertices=self.vertices.astype(np.float32),
            faces=self.faces.astype(np.int32),
        )

    def __len__(self) -> int:
        return int(self.region_ids.size)

    def has_region(self, region_id: int) -> bool:
        return int(region_id) in self._id_to_index

    def mesh(self, region_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return (vertices, faces) for *region_id*, or None if missing.

        Faces are remapped to local indices into the returned vertex array.
        """
        idx = self._id_to_index.get(int(region_id))
        if idx is None:
            return None
        v0, v1 = int(self.vert_offsets[idx]), int(self.vert_offsets[idx + 1])
        f0, f1 = int(self.face_offsets[idx]), int(self.face_offsets[idx + 1])
        verts = self.vertices[v0:v1]
        faces = self.faces[f0:f1] - v0
        return verts, faces

    def aabb(self, region_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        m = self.mesh(region_id)
        if m is None or m[0].size == 0:
            return None
        verts = m[0]
        return verts.min(axis=0), verts.max(axis=0)


def default_mesh_path(ccf_dir: Path | str, resolution_um: float = 25.0) -> Path:
    res = int(round(float(resolution_um)))
    return Path(ccf_dir) / f"region_meshes_{res}um.npz"


def build_store_from_meshes(
    meshes: Dict[int, Tuple[np.ndarray, np.ndarray]],
    *,
    resolution_um: float,
    volume_shape: Tuple[int, int, int],
) -> RegionMeshStore:
    """Pack per-region (verts, faces) into a store. Faces must be local (0..V-1)."""
    ids = np.array(sorted(int(k) for k in meshes.keys()), dtype=np.int32)
    vert_parts: List[np.ndarray] = []
    face_parts: List[np.ndarray] = []
    vert_offsets = [0]
    face_offsets = [0]
    v_base = 0
    for rid in ids.tolist():
        verts, faces = meshes[rid]
        verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        vert_parts.append(verts)
        face_parts.append(faces + v_base)
        v_base += verts.shape[0]
        vert_offsets.append(v_base)
        face_offsets.append(face_offsets[-1] + faces.shape[0])
    vertices = (
        np.concatenate(vert_parts, axis=0)
        if vert_parts
        else np.zeros((0, 3), dtype=np.float32)
    )
    faces_all = (
        np.concatenate(face_parts, axis=0)
        if face_parts
        else np.zeros((0, 3), dtype=np.int32)
    )
    return RegionMeshStore(
        resolution_um=float(resolution_um),
        volume_shape=tuple(int(x) for x in volume_shape),
        region_ids=ids,
        vert_offsets=np.asarray(vert_offsets, dtype=np.int64),
        face_offsets=np.asarray(face_offsets, dtype=np.int64),
        vertices=vertices,
        faces=faces_all,
        _id_to_index={int(rid): i for i, rid in enumerate(ids.tolist())},
    )
