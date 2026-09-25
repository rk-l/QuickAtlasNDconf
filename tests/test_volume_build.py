"""Tests for volume_build.process_extracted_slice."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.volume_build import process_extracted_slice


def test_process_identity_passthrough():
    raw = np.ones((4, 4), dtype=np.int32) * 7
    out = process_extracted_slice(
        raw,
        base_params_dict={"display_scale": 1.0, "offset_x": 0, "offset_y": 0},
        comp_h=4,
        comp_w=4,
        cr0=0,
        cr1=4,
        cc0=0,
        cc1=4,
        out_h=4,
        out_w=4,
        use_smooth=False,
        sel_ids=(),
        has_composite=False,
        match_input=False,
        warp_map_x=None,
        warp_map_y=None,
        threshold=0.5,
    )
    assert out.shape == (4, 4)
    assert out[0, 0] == 7  # after Y flip, same constant
