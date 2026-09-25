"""cv2.remap must accept CCF annotation dtypes (uint32)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transforms.nonlinear import NonlinearTransform


def test_apply_warp_uint32_labels():
    img = np.zeros((32, 32), dtype=np.uint32)
    img[8:24, 8:24] = 1005
    markers = {
        0: {"source": (8.0, 8.0), "target": (10.0, 9.0)},
        1: {"source": (20.0, 20.0), "target": (22.0, 21.0)},
    }
    out = NonlinearTransform.apply_warp(img, markers, is_annotation=True)
    assert out.dtype == np.int32
    assert 1005 in np.unique(out)
