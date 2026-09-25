"""Marker sync helpers shared across tabs."""

from __future__ import annotations

import numpy as np

from ..models.project_state import ProjectState


def sync_markers_from_viewer(viewer, state: ProjectState) -> int:
    """Read Marker Source/Target point layers into ``state.markers``. Returns pair count."""
    if "Marker Source" not in viewer.layers or "Marker Target" not in viewer.layers:
        return len(state.markers)
    src = np.asarray(viewer.layers["Marker Source"].data)
    tgt = np.asarray(viewer.layers["Marker Target"].data)
    n = min(len(src), len(tgt))
    state.markers = {}
    for i in range(n):
        state.markers[i] = {
            "source": (float(src[i, 1]), float(src[i, 0])),
            "target": (float(tgt[i, 1]), float(tgt[i, 0])),
        }
    return n
