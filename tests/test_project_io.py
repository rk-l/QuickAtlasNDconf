"""Tests for project file IO."""

import json
import tempfile
from pathlib import Path

from src.models.project_state import AffineParams, ProjectState
from src.utils.project_io import save_project, load_project_file, apply_project_to_state


def test_affine_params_roundtrip():
    p = AffineParams(pos_x=100.0, rot_z=15.0)
    d = p.to_dict()
    p2 = AffineParams.from_dict(d)
    assert p2.pos_x == 100.0
    assert p2.rot_z == 15.0


def test_project_save_load_roundtrip():
    state = ProjectState()
    state.target_path = "/tmp/target.nd2"
    state.input_path = "/tmp/input.nd2"
    state.ccf_path = "/tmp/ccf"
    state.affine = AffineParams(pos_z=200.0)
    state.markers = {0: {"source": (1.0, 2.0), "target": (3.0, 4.0)}}
    state.selected_region_ids = [312, 549]
    tab4 = {"z_top": 180.0, "build_mode": "Full Sample"}
    tab5 = {"offset_x": 1.5, "multilabel": True}

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "test.quickatlas"
        save_project(path, state, tab4_prefs=tab4, tab5_prefs=tab5)
        data = load_project_file(path)
        assert data["version"] == 1
        assert data["selected_region_ids"] == [312, 549]
        assert data["tab4"]["z_top"] == 180.0

        state2 = ProjectState()
        loaded = apply_project_to_state(state2, data)
        assert state2.affine.pos_z == 200.0
        assert len(state2.markers) == 1
        assert state2.selected_region_ids == [312, 549]
        assert loaded["tab5"]["offset_x"] == 1.5
