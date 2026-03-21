"""
Test script: load a multi-color region image, apply morphological smoothing
(closing + opening) per region, save result for comparison.
Usage: python smooth_mask_test.py
"""
import numpy as np
from pathlib import Path

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
from scipy import ndimage

def _disk(radius: int):
    """Binary disk structuring element for 2D."""
    r = max(1, int(radius))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y <= r * r + 0.5).astype(np.uint8)

def rgb_to_label_mask(rgb: np.ndarray, n_colors: int = 6):
    """Convert RGB to label mask with exactly n_colors regions (0=black background)."""
    from scipy.cluster.vq import kmeans2
    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3).astype(np.float64)
    # Black background: label 0
    black = np.all(flat < 20, axis=1)
    nonblack = ~black
    if nonblack.sum() == 0:
        return np.zeros((h, w), dtype=np.int32), {0: (0, 0, 0)}
    # Cluster non-black pixels into n_colors
    X = flat[nonblack]
    centroids, labels_nb = kmeans2(X, n_colors, minit="++", seed=42)
    label_flat = np.zeros(h * w, dtype=np.int32)
    label_flat[black] = 0
    label_flat[nonblack] = labels_nb.astype(np.int32) + 1  # 1..n_colors
    id_to_color = {0: (0, 0, 0)}
    for i in range(n_colors):
        id_to_color[i + 1] = tuple(int(round(c)) for c in centroids[i])
    return label_flat.reshape(h, w), id_to_color

def label_mask_to_rgb(labels: np.ndarray, id_to_color: dict) -> np.ndarray:
    """Convert label mask back to RGB."""
    out = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for rid, color in id_to_color.items():
        out[labels == rid] = color
    return out

def smooth_mask_morphological(
    labels: np.ndarray, radius: int = 2, iterations: int = 1
) -> np.ndarray:
    """Per-region closing then opening with disk kernel. Repeat iterations times."""
    current = np.asarray(labels, dtype=np.int32)
    se = _disk(radius)
    for _ in range(iterations):
        out = np.zeros_like(current, dtype=np.int32)
        for rid in np.unique(current):
            if rid == 0:
                continue
            binary = (current == rid).astype(np.uint8)
            closed = ndimage.binary_closing(binary, structure=se)
            opened = ndimage.binary_opening(closed, structure=se)
            out[opened > 0] = rid
        current = out
    return current

def main():
    # 6色画像があればそれを使う（なければ元画像）
    src = Path("/Users/reon/Desktop/Screenshot 2026-03-05 at 3.18.24_6colors.png")
    if not src.exists():
        src = Path("/Users/reon/Desktop/Screenshot 2026-03-05 at 3.18.24.png")
    if not src.exists():
        print(f"File not found: {src}")
        return
    # Load with numpy via imageio or PIL (no cv2 dependency for load/save)
    try:
        from PIL import Image
        rgb = np.array(Image.open(str(src)).convert("RGB"))
    except Exception as e:
        print(f"Load failed: {e}")
        return

    N_COLORS = 6
    labels, id_to_color = rgb_to_label_mask(rgb, n_colors=N_COLORS)
    unique = np.unique(labels)
    n_regions = len(unique) - (1 if 0 in unique else 0)
    print(f"Loaded: {labels.shape}, requested {N_COLORS} colors")
    print(f"認識した色領域数: {n_regions} (ラベル: {unique.tolist()})")
    if n_regions != N_COLORS:
        print(f"Warning: 6色想定だが {n_regions} 領域のみ検出")

    # Save 6-color quantized version (no smoothing) for comparison
    q_rgb = label_mask_to_rgb(labels, id_to_color)
    Image.fromarray(q_rgb).save(str(src.parent / f"{src.stem}_6colors.png"))
    print(f"Saved: {src.stem}_6colors.png (quantized, no smooth)")

    for radius in [1, 2, 3, 5, 10]:
        smoothed = smooth_mask_morphological(labels, radius=radius)
        out_rgb = label_mask_to_rgb(smoothed, id_to_color)
        out_path = src.parent / f"{src.stem}_smooth_r{radius}.png"
        Image.fromarray(out_rgb).save(str(out_path))
        print(f"Saved: {out_path}")

    # Radius 5, 5 iterations
    smoothed = smooth_mask_morphological(labels, radius=5, iterations=5)
    out_rgb = label_mask_to_rgb(smoothed, id_to_color)
    out_path = src.parent / f"{src.stem}_smooth_r5_x5.png"
    Image.fromarray(out_rgb).save(str(out_path))
    print(f"Saved: {out_path} (r=5, 5 iterations)")

    print("Done. Compare original vs _smooth_r*.png and _smooth_r5_x5.png")

if __name__ == "__main__":
    main()
