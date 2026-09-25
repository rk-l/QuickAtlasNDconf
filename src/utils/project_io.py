"""QuickAtlas project file save/load (.quickatlas JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..models.project_state import AffineParams, ProjectState

PROJECT_VERSION = 1


def _markers_to_json(markers: dict) -> dict:
    return {
        str(k): {"source": list(v["source"]), "target": list(v["target"])}
        for k, v in markers.items()
    }


def _markers_from_json(raw: dict) -> dict:
    out = {}
    for k, v in raw.items():
        out[int(k)] = {
            "source": tuple(v["source"]),
            "target": tuple(v["target"]),
        }
    return out


def build_project_dict(
    state: ProjectState,
    *,
    tab4_prefs: Optional[dict] = None,
    tab5_prefs: Optional[dict] = None,
    ui_prefs: Optional[dict] = None,
) -> dict:
    """Serialize project metadata (paths + params, not volume arrays)."""
    return {
        "version": PROJECT_VERSION,
        "target_path": state.target_path,
        "input_path": state.input_path,
        "ccf_path": state.ccf_path,
        "affine": state.affine.to_dict(),
        "markers": _markers_to_json(state.markers),
        "selected_region_ids": list(state.selected_region_ids),
        "tab4": tab4_prefs or {},
        "tab5": tab5_prefs or {},
        "ui": ui_prefs or {},
    }


def save_project(
    path: Path,
    state: ProjectState,
    *,
    tab4_prefs: Optional[dict] = None,
    tab5_prefs: Optional[dict] = None,
    ui_prefs: Optional[dict] = None,
) -> None:
    data = build_project_dict(
        state,
        tab4_prefs=tab4_prefs,
        tab5_prefs=tab5_prefs,
        ui_prefs=ui_prefs,
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_project_file(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Project file must be a JSON object")
    return data


def apply_project_to_state(state: ProjectState, data: dict) -> Dict[str, Any]:
    """Apply loaded project JSON to ``state``. Returns tab4/tab5/ui prefs dict."""
    if "affine" in data:
        state.affine = AffineParams.from_dict(data["affine"])
    if "markers" in data:
        state.markers = _markers_from_json(data.get("markers", {}))
    state.selected_region_ids = [
        int(x) for x in data.get("selected_region_ids", [])
    ]
    if data.get("ccf_path"):
        state.ccf_path = data["ccf_path"]
    return {
        "target_path": data.get("target_path"),
        "input_path": data.get("input_path"),
        "tab4": data.get("tab4", {}),
        "tab5": data.get("tab5", {}),
        "ui": data.get("ui", {}),
    }
