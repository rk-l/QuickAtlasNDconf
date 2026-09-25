"""
Fast nonlinear warp using Delaunay triangulation + cv2.remap.
Orders of magnitude faster than v9's per-pixel Python loop.
"""

import numpy as np
import cv2
import os
from scipy.spatial import Delaunay
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Optional


_PARALLEL_MIN_REGIONS = 4


def _parallel_workers(n_regions: int, cap: int = 8) -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(n_regions, cap, cpu))


class NonlinearTransform:

    @staticmethod
    def build_remap(
        markers: Dict[int, Dict[str, Tuple[float, float]]],
        image_shape: Tuple[int, int],
        output_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build dense remap arrays from sparse marker correspondences.

        Each marker has 'source' (atlas pixel) and 'target' (composite pixel).
        The warp maps *output* pixel -> *source* sample coord (inverse mapping).

        Returns (map_x, map_y) ready for cv2.remap.
        """
        h, w = image_shape
        oh, ow = output_shape or (h, w)

        if len(markers) == 0:
            # identity map
            map_x = np.tile(np.arange(ow, dtype=np.float32), (oh, 1))
            map_y = np.tile(np.arange(oh, dtype=np.float32)[:, None], (1, ow))
            return map_x, map_y

        # Collect points
        src_pts, dst_pts = [], []
        for m in markers.values():
            src_pts.append(m["source"])
            dst_pts.append(m["target"])

        # Add corners 10% outside bounds (VisuAlign-style)
        for cx, cy in [
            (-ow * 0.1, -oh * 0.1),
            (ow * 1.1, -oh * 0.1),
            (-ow * 0.1, oh * 1.1),
            (ow * 1.1, oh * 1.1),
        ]:
            dst_pts.append((cx, cy))
            src_pts.append((cx * w / ow if ow != 0 else cx,
                            cy * h / oh if oh != 0 else cy))

        src_arr = np.array(src_pts, dtype=np.float32)
        dst_arr = np.array(dst_pts, dtype=np.float32)

        # Delaunay on destination (output) points
        try:
            tri = Delaunay(dst_arr)
        except Exception as e:
            print(f"[Warp] Delaunay failed: {e}")
            map_x = np.tile(np.arange(ow, dtype=np.float32), (oh, 1))
            map_y = np.tile(np.arange(oh, dtype=np.float32)[:, None], (1, ow))
            return map_x, map_y

        # Flatten output pixel coords
        yy, xx = np.mgrid[:oh, :ow]
        pts = np.column_stack([xx.ravel().astype(np.float32),
                               yy.ravel().astype(np.float32)])
        simplex_idx = tri.find_simplex(pts)

        map_x = xx.astype(np.float32).copy()  # default identity
        map_y = yy.astype(np.float32).copy()

        for si in range(len(tri.simplices)):
            mask = simplex_idx == si
            if not mask.any():
                continue
            verts = tri.simplices[si]
            d0, d1, d2 = dst_arr[verts]
            s0, s1, s2 = src_arr[verts]

            # Affine: dst -> src for this triangle
            dst_tri = np.float32([d0, d1, d2])
            src_tri = np.float32([s0, s1, s2])
            try:
                M = cv2.getAffineTransform(dst_tri, src_tri)  # 2x3
            except cv2.error:
                continue

            tri_pts = pts[mask]
            ones = np.ones((tri_pts.shape[0], 1), dtype=np.float32)
            homog = np.hstack([tri_pts, ones])  # N x 3
            mapped = homog @ M.T  # N x 2

            flat_idx = np.where(mask)[0]
            rows = flat_idx // ow
            cols = flat_idx % ow
            map_x[rows, cols] = mapped[:, 0]
            map_y[rows, cols] = mapped[:, 1]

        return map_x.astype(np.float32), map_y.astype(np.float32)

    @staticmethod
    def warp_points_forward(
        markers: Dict[int, Dict[str, Tuple[float, float]]],
        points_xy: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> np.ndarray:
        """Map source (atlas-placed) points → target (composite) via Delaunay.

        Inverse of the dense remap in :meth:`build_remap` (which is dest→source).
        *points_xy* is (N, 2) float as (x=col, y=row). Returns same shape.
        """
        points_xy = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
        if points_xy.size == 0:
            return points_xy.copy()
        h, w = image_shape
        if len(markers) == 0:
            return points_xy.copy()

        src_pts, dst_pts = [], []
        for m in markers.values():
            src_pts.append(m["source"])
            dst_pts.append(m["target"])
        for cx, cy in [
            (-w * 0.1, -h * 0.1),
            (w * 1.1, -h * 0.1),
            (-w * 0.1, h * 1.1),
            (w * 1.1, h * 1.1),
        ]:
            src_pts.append((cx, cy))
            dst_pts.append((cx, cy))

        src_arr = np.array(src_pts, dtype=np.float32)
        dst_arr = np.array(dst_pts, dtype=np.float32)
        try:
            tri = Delaunay(src_arr)
        except Exception:
            return points_xy.copy()

        simplex_idx = tri.find_simplex(points_xy)
        out = points_xy.copy()
        for si in range(len(tri.simplices)):
            mask = simplex_idx == si
            if not np.any(mask):
                continue
            verts = tri.simplices[si]
            s0, s1, s2 = src_arr[verts]
            d0, d1, d2 = dst_arr[verts]
            try:
                M = cv2.getAffineTransform(
                    np.float32([s0, s1, s2]), np.float32([d0, d1, d2]),
                )
            except cv2.error:
                continue
            pts = points_xy[mask]
            ones = np.ones((pts.shape[0], 1), dtype=np.float32)
            out[mask] = np.hstack([pts, ones]) @ M.T
        return out.astype(np.float32)

    @staticmethod
    def _remap_src(image: np.ndarray, is_annotation: bool) -> np.ndarray:
        """OpenCV 4.x remap rejects uint32; CCF IDs fit in int32."""
        if is_annotation or image.dtype == np.uint32:
            return np.asarray(image, dtype=np.int32)
        return image

    @staticmethod
    def apply_warp(
        image: np.ndarray,
        markers: Dict[int, Dict[str, Tuple[float, float]]],
        output_shape: Optional[Tuple[int, int]] = None,
        is_annotation: bool = False,
    ) -> np.ndarray:
        """Warp *image* according to *markers*.  Fast path via cv2.remap."""
        h, w = image.shape[:2]
        oh, ow = output_shape or (h, w)
        map_x, map_y = NonlinearTransform.build_remap(markers, (h, w), (oh, ow))
        interp = cv2.INTER_NEAREST if is_annotation else cv2.INTER_LINEAR
        src = NonlinearTransform._remap_src(image, is_annotation)
        return cv2.remap(src, map_x, map_y, interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    @staticmethod
    def remap_nearest(
        image: np.ndarray,
        map_x: np.ndarray,
        map_y: np.ndarray,
    ) -> np.ndarray:
        """Apply pre-computed remap with INTER_NEAREST (for labels).

        OpenCV remap does not accept uint32; labels are cast to int32.
        """
        src = NonlinearTransform._remap_src(image, is_annotation=True)
        out = cv2.remap(src, map_x, map_y, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out

    @staticmethod
    def warp_annotation_smooth(
        label_map: np.ndarray,
        map_x: np.ndarray,
        map_y: np.ndarray,
        region_ids: List[int],
        threshold: float = 0.5,
        soften_sigma: float = 0.0,
    ) -> np.ndarray:
        """Warp label map with smooth boundaries via per-ID LINEAR remap + argmax.

        Same strategy as resize_annotation_smooth but applied to warp:
        each region ID is converted to a float mask, warped with INTER_LINEAR,
        optionally Gaussian-softened, then all masks are combined via argmax.
        """
        from ..utils.smooth_resize import _soften_float_mask, _argmax_labels

        h, w = map_x.shape[:2]
        if len(region_ids) == 0:
            return np.zeros((h, w), dtype=np.int32)

        acc = np.zeros((h, w, len(region_ids)), dtype=np.float32)

        def _warp_one(i_rid):
            i, rid = i_rid
            mask = (label_map == rid).astype(np.float32)
            warped = cv2.remap(mask, map_x, map_y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return i, _soften_float_mask(warped, soften_sigma)

        n_ids = len(region_ids)
        if n_ids >= _PARALLEL_MIN_REGIONS:
            workers = _parallel_workers(n_ids)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, warped in pool.map(_warp_one, enumerate(region_ids)):
                    acc[:, :, i] = warped
        else:
            for i, rid in enumerate(region_ids):
                mask = (label_map == rid).astype(np.float32)
                warped = cv2.remap(
                    mask, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                acc[:, :, i] = _soften_float_mask(warped, soften_sigma)

        return _argmax_labels(acc, region_ids, threshold)
