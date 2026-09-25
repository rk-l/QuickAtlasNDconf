import cv2
import numpy as np
from PIL import Image

IMG_PATH = "/Users/reon/Desktop/Screenshot 2026-03-05 at 3.18.24_6colors.png"
# PILで読み込み（cv2.imreadが無い環境対応）、BGRに変換
pil_img = Image.open(IMG_PATH).convert("RGB")
img = np.array(pil_img)[:, :, ::-1].copy()  # RGB -> BGR
if img.size == 0:
    raise SystemExit(f"Failed to load: {IMG_PATH}")

# --- 6色セグメント（k-meansで黒背景 + 6領域）---
def rgb_to_label_mask_bgr(bgr: np.ndarray, n_colors: int = 6):
    from scipy.cluster.vq import kmeans2
    h, w = bgr.shape[:2]
    flat = bgr.reshape(-1, 3).astype(np.float64)
    black = np.all(flat < 20, axis=1)
    nonblack = ~black
    if nonblack.sum() == 0:
        return np.zeros((h, w), dtype=np.int32), {0: (0, 0, 0)}
    X = flat[nonblack]
    centroids, labels_nb = kmeans2(X, n_colors, minit="++", seed=42)
    label_flat = np.zeros(h * w, dtype=np.int32)
    label_flat[black] = 0
    label_flat[nonblack] = labels_nb.astype(np.int32) + 1
    id_to_color = {0: (0, 0, 0)}
    for i in range(n_colors):
        id_to_color[i + 1] = tuple(int(round(c)) for c in centroids[i])
    return label_flat.reshape(h, w), id_to_color

labels, id_to_color = rgb_to_label_mask_bgr(img, n_colors=6)
unique_ids = np.unique(labels)
n_regions = len(unique_ids) - (1 if 0 in unique_ids else 0)
print(f"認識した色領域数: {n_regions} (ラベル: {unique_ids.tolist()})")
assert n_regions == 6, f"6色であるべきが {n_regions} 領域検出"

# 6色だけの画像を保存（認識確認用）
h, w = img.shape[:2]
quantized = np.zeros((h, w, 3), dtype=np.uint8)
for rid, color in id_to_color.items():
    quantized[labels == rid] = color
cv2.imwrite(IMG_PATH.replace(".png", "_6colors_quantized.png"), quantized)
print("Saved: ..._6colors_quantized.png (6色認識結果)")

# --- 従来: 黒以外1マスクで滑らか ---
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
mask = (gray > 20).astype(np.uint8) * 255
smooth_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
smooth_mask = cv2.morphologyEx(smooth_mask, cv2.MORPH_OPEN, kernel)
blurred_mask = cv2.GaussianBlur(smooth_mask, (7, 7), 0)
_, final_mask = cv2.threshold(blurred_mask, 127, 255, cv2.THRESH_BINARY)
result_smooth = cv2.bitwise_and(img, img, mask=final_mask)
cv2.imwrite(IMG_PATH.replace(".png", "_smoothed.png"), result_smooth)
print("Saved: ..._smoothed.png (従来の1マスク平滑化)")

# --- convex_hull: 各色領域を凸包で置き換え ---
result_hull = np.zeros_like(img)
for rid in unique_ids:
    if rid == 0:
        continue
    binary = (labels == rid).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros_like(binary)
    for cnt in contours:
        if cv2.contourArea(cnt) < 10:
            continue
        hull = cv2.convexHull(cnt)
        cv2.drawContours(hull_mask, [hull], 0, 255, -1)
    result_hull[hull_mask > 0] = np.array(id_to_color[rid], dtype=np.uint8)

cv2.imwrite(IMG_PATH.replace(".png", "_convex_hull.png"), result_hull)
print("Saved: ..._convex_hull.png (各領域を凸包で描画)")

# 凸包マスクをさらに滑らかにした版（オプション）
kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
result_hull_smooth = np.zeros_like(img)
for rid in unique_ids:
    if rid == 0:
        continue
    binary = (labels == rid).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros_like(binary)
    for cnt in contours:
        if cv2.contourArea(cnt) < 10:
            continue
        hull = cv2.convexHull(cnt)
        cv2.drawContours(hull_mask, [hull], 0, 255, -1)
    hull_mask = cv2.morphologyEx(hull_mask, cv2.MORPH_CLOSE, kernel_small)
    hull_mask = cv2.GaussianBlur(hull_mask, (5, 5), 0)
    _, hull_mask = cv2.threshold(hull_mask, 127, 255, cv2.THRESH_BINARY)
    result_hull_smooth[hull_mask > 0] = np.array(id_to_color[rid], dtype=np.uint8)
cv2.imwrite(IMG_PATH.replace(".png", "_convex_hull_smooth.png"), result_hull_smooth)
print("Saved: ..._convex_hull_smooth.png (凸包＋軽いモルフォロジー)")

# --- 元の形状を反映する方法（凸包より細かい）---
# 凸包 → approxPolyDP(ε大) → approxPolyDP(ε小) → 領域モルフォ の順で元形状に近づく
# approxPolyDP: 輪郭を多角形で近似。εが小さいほど細かく凹みも保持。0.01〜0.05 が目安
def draw_approx_contours(labels, unique_ids, id_to_color, epsilon_ratio=0.02):
    out = np.zeros_like(img)
    for rid in unique_ids:
        if rid == 0:
            continue
        binary = (labels == rid).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 10:
                continue
            arclen = cv2.arcLength(cnt, True)
            eps = max(1.0, arclen * epsilon_ratio)
            approx = cv2.approxPolyDP(cnt, eps, True)
            cv2.drawContours(out, [approx], 0, id_to_color[rid], -1)
    return out

result_approx = draw_approx_contours(labels, unique_ids, id_to_color, epsilon_ratio=0.02)
cv2.imwrite(IMG_PATH.replace(".png", "_approx_contour.png"), result_approx)
print("Saved: ..._approx_contour.png (approxPolyDP ε=2%, 元形状に近い)")

# より細かくしたい場合の例（ε=1%）
result_approx_fine = draw_approx_contours(labels, unique_ids, id_to_color, epsilon_ratio=0.005)
cv2.imwrite(IMG_PATH.replace(".png", "_approx_contour_fine.png"), result_approx_fine)
print("Saved: ..._approx_contour_fine.png (approxPolyDP ε=1%, より細かい)")

# --- 領域ごとモルフォロジー: 境界だけ滑らかにし形状はほぼそのまま ---
kernel_region = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
result_morph = np.zeros_like(img)
for rid in unique_ids:
    if rid == 0:
        continue
    binary = (labels == rid).astype(np.uint8) * 255
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_region)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_region)
    result_morph[opened > 0] = np.array(id_to_color[rid], dtype=np.uint8)
cv2.imwrite(IMG_PATH.replace(".png", "_per_region_morph.png"), result_morph)
print("Saved: ..._per_region_morph.png (領域ごとCLOSE+OPEN、形状ほぼ維持)")
