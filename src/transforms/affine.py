"""Affine 3D slice extraction from atlas volumes."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from typing import Tuple, Union
from ..models.project_state import AffineParams


class AffineTransform:

    @staticmethod
    def _slice_coord_grid(
        params: AffineParams,
        output_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build per-pixel (cz_offset, cy, cx) for oblique slice sampling.

        cz for a slice at atlas Z ``z`` is ``z + cz_offset``.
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

        cz_offset = grid_u * u[2] + grid_v * v[2]
        cy = params.pos_y + grid_u * u[1] + grid_v * v[1]
        cx = params.pos_x + grid_u * u[0] + grid_v * v[0]
        return cz_offset.astype(np.float32), cy.astype(np.float32), cx.astype(np.float32)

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
        batch = AffineTransform.extract_slices_batch(
            volume, params, [params.pos_z], output_shape, is_annotation=is_annotation
        )
        return batch[0]

    @staticmethod
    def extract_slices_batch(
        volume: np.ndarray,
        base_params: AffineParams,
        z_values: Union[np.ndarray, list],
        output_shape: Tuple[int, int],
        is_annotation: bool = False,
    ) -> np.ndarray:
        """
        Extract multiple oblique slices in one ``map_coordinates`` call.

        Parameters
        ----------
        volume : (Z, Y, X)
        base_params : AffineParams; only ``pos_z`` varies per slice via *z_values*
        z_values : length N — atlas Z coordinate for each slice
        output_shape : (out_h, out_w)

        Returns
        -------
        (N, out_h, out_w) array
        """
        z_arr = np.asarray(z_values, dtype=np.float32).ravel()
        out_h, out_w = output_shape
        if z_arr.size == 0:
            return np.zeros((0, out_h, out_w), dtype=volume.dtype if is_annotation else np.float32)

        cz_offset, cy, cx = AffineTransform._slice_coord_grid(base_params, output_shape)
        n_slices = int(z_arr.size)
        cz = z_arr[:, np.newaxis, np.newaxis] + cz_offset[np.newaxis, :, :]
        cy_b = np.broadcast_to(cy, (n_slices, out_h, out_w))
        cx_b = np.broadcast_to(cx, (n_slices, out_h, out_w))
        coords = np.stack([cz, cy_b, cx_b], axis=0).reshape(3, -1)

        order = 0 if is_annotation else 1
        flat = map_coordinates(
            volume, coords, order=order, mode="constant", cval=0, prefilter=False,
        )
        return flat.reshape(n_slices, out_h, out_w)

    @staticmethod
    def hires_params(
        params: AffineParams,
        native_hw: Tuple[int, int],
        out_hw: Tuple[int, int],
    ) -> AffineParams:
        """Params for QuickNII-style dense plane sampling.

        Same atlas FOV as ``extract_slice(..., native_hw)``, but the cut is
        sampled on an ``out_hw`` pixel grid (no NEAREST upscale afterward).
        """
        ny, nx = int(native_hw[0]), int(native_hw[1])
        oh, ow = int(out_hw[0]), int(out_hw[1])
        p = AffineParams.from_dict(params.to_dict())
        p.scale_x = float(params.scale_x) * (nx / max(1, ow))
        p.scale_y = float(params.scale_y) * (ny / max(1, oh))
        return p
