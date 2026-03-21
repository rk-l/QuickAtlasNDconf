"""Affine 3D slice extraction from atlas volumes."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from typing import Tuple
from ..models.project_state import AffineParams


class AffineTransform:

    @staticmethod
    def extract_slice(
        volume: np.ndarray,
        params: AffineParams,
        output_shape: Tuple[int, int] = (320, 456),
        is_annotation: bool = False,
    ) -> np.ndarray:
        """
        Extract an oblique 2D slice from a 3D volume.

        Parameters
        ----------
        volume : (Z, Y, X) array
        params : AffineParams with position / rotation / scale
        output_shape : (height, width) of the output slice
        is_annotation : if True, use nearest-neighbor interpolation

        Returns
        -------
        2D array of shape *output_shape*
        """
        out_h, out_w = output_shape
        rot = Rotation.from_euler(
            "xyz",
            [np.deg2rad(params.rot_x), np.deg2rad(params.rot_y), np.deg2rad(params.rot_z)],
        )
        R = rot.as_matrix()
        u = R[:, 0] * params.scale_x
        v = R[:, 1] * params.scale_y

        uu = np.linspace(-out_w / 2, out_w / 2, out_w, dtype=np.float32)
        vv = np.linspace(-out_h / 2, out_h / 2, out_h, dtype=np.float32)
        grid_u, grid_v = np.meshgrid(uu, vv)

        cz = params.pos_z + grid_u * u[2] + grid_v * v[2]
        cy = params.pos_y + grid_u * u[1] + grid_v * v[1]
        cx = params.pos_x + grid_u * u[0] + grid_v * v[0]
        coords = np.array([cz, cy, cx], dtype=np.float32)

        order = 0 if is_annotation else 1
        return map_coordinates(volume, coords, order=order, mode="constant", cval=0, prefilter=False)
