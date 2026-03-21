# 3D Volume Atlas 輪郭滑らか化 — パイプラインを壊さない実装の詳細

## 目的

作成される 3D Volume Atlas の**輪郭を滑らかにする**。既存の幾何（affine / warp / crop）は変えず、**アノテーションのリサンプリングだけ**を「滑らか割り当て」に差し替える。

---

## パイプラインの整理（1 スライスあたり）

| # | 処理 | 入出力 shape | リサンプリング | 備考 |
|---|------|----------------|----------------|------|
| 1 | `AffineTransform.extract_slice` | (Z,Y,X) → (ny_atlas, nx_atlas) | `map_coordinates` order=0 | 3D→2D。変更しない（atlas 解像度の出所）。 |
| 2 | Y 反転 | (ny_atlas, nx_atlas) | なし | 変更しない。 |
| **3** | **リサイズ → composite スケール** | (ny_atlas, nx_atlas) → (scaled_h, scaled_w) | **現状: cv2.resize INTER_NEAREST** | **ここを滑らか化する。** |
| 4 | キャンバスに配置 | (scaled_h, scaled_w) → (comp_h, comp_w) | なし（コピーのみ） | 変更しない。 |
| **5** | **NonlinearTransform.apply_warp** | (comp_h, comp_w) → (comp_h, comp_w) | **cv2.remap INTER_NEAREST** | ラベルなので NEAREST のまま（変更しない）。 |
| 6 | 入力 footprint でクロップ | (comp_h, comp_w) → (crop_h, crop_w) | なし | 変更しない。 |
| **7** | **出力解像度へリサイズ** | (crop_h, crop_w) → (out_h, out_w) | smooth path: `resize_annotation_smooth`、通常 path: NEAREST | 変更対象。 |

Smooth path では **ステップ 3 と 7** を `resize_annotation_smooth` に差し替え。Z は v10 と同様に **n_slices 回フルパイプライン**（3 枚＋Z 補間は廃止）。

---

## Affine / Nonlinear への影響の有無（確認済み）

- **Affine**: `base_params`（offset, display_scale, pos_z 等）は一切変更していない。`extract_slice` の呼び方・引数も同じ。変更しているのは「extract の結果を NEAREST でリサイズするか、smooth でリサイズするか」だけ。配置に使う `ox, oy, r0, r1, c0, c1` はすべて affine から計算したままなので、**Affine には影響しない**。
- **Nonlinear**: `apply_warp(ann_slice, markers, ...)` の呼び方・`markers` はそのまま。渡す `ann_slice` の shape (comp_h, comp_w) も同じで、中身が「滑らかリサイズされたラベル」に変わるだけ。ワープの写像は markers で決まっており変更していないので、**Nonlinear には影響しない**。

結論: 輪郭滑らか化は「リサンプリング方法の差し替え」のみで、Affine/Nonlinear のパラメータと幾何には影響しない。

---

## 契約（パイプラインを壊さないために守ること）

- **幾何**: affine パラメータ・markers・Z 範囲・crop 範囲（cr0, cc0, cr1, cc1）は一切変えない。
- **データ型**: 各ステップの出力は従来どおり int32 ラベルマップ（0 または region ID）。
- **分岐**: 「Smooth contours」ON のときだけステップ 3 と 7 を滑らか化。OFF のときは従来どおり NEAREST のみ（既存挙動を維持）。
- **後続**: Tab 4 や保存は「volume が (n_slices, out_h, out_w) int32」である前提でそのまま使える。

---

## ステップ 3 を滑らかにする（差し替え内容）

### 現状（smooth path 内）

```python
ann_scaled = cv2.resize(
    ann_slice.astype(np.float32), (scaled_w, scaled_h),
    interpolation=cv2.INTER_NEAREST
).astype(np.int32)
```

### 変更後

- **入力**: `ann_slice` は (ny_atlas, nx_atlas) のラベル。smooth path では **selected_region_ids 以外は使わない**ので、先に 0 にしておく。
- **処理**: `resize_annotation_smooth(ann_slice_filtered, (scaled_h, scaled_w), sel_ids)` で (scaled_h, scaled_w) のラベルを得る。
- **出力**: (scaled_h, scaled_w) int32。その後の「キャンバスへのコピー」のロジック（r0, r1, c0, c1, sr0, sc0, rh, rw）は**そのまま**。shape が同じなのでパイプラインは壊れない。

### 手順（smooth path のみ）

1. 反転まで同じ: `ann_slice = AffineTransform.extract_slice(...); ann_slice = ann_slice[::-1, :]`
2. **フィルタ**: `ann_slice_filtered = np.where(np.isin(ann_slice, sel_ids), ann_slice.astype(np.int32), 0)`  
   - これで selected 以外は 0。smooth path では元から「選択領域だけ」の volume を作る前提と一致。
3. **滑らかリサイズ**: `ann_scaled = resize_annotation_smooth(ann_slice_filtered, (scaled_h, scaled_w), sel_ids)`  
   - 既存の `resize_annotation_smooth(ann_crop, out_shape, region_ids)` をそのまま利用。out_shape に (scaled_h, scaled_w) を渡すだけ。
4. 以降は従来どおり: `ann_canvas[r0:r1, c0:c1] = ann_scaled[sr0:sr0+rh, sc0:sc0+rw]` など。

---

## ステップ 5（ワープ）を変えない理由

- `apply_warp` は `cv2.remap(..., INTER_NEAREST)` でラベルを再サンプリングしている。
- ここを INTER_LINEAR にすると、境界で異なる ID が混ざり、小数値になってラベルとして解釈できなくなる。
- 滑らか化は「リサイズ」に限定し、ワープは NEAREST のままにする。幾何は markers で決まっており、輪郭の見た目は主にステップ 3 と 7 のリサイズで決まる。

---

## ステップ 7 について

- smooth path では既に `resize_annotation_smooth(crop_filtered, (out_h, out_w), sel_ids)` を使用している。
- 追加変更は不要。ステップ 3 を滑らかにすれば、crop の入力も滑らかになり、ステップ 7 の出力がさらに自然になる。

---

## 通常 path（Smooth contours OFF）について

- 通常 path は **一切変更しない**。n_slices 回のループと NEAREST リサイズは従来どおり。
- これにより「Smooth contours OFF ＝ 従来どおり」が保証され、パイプラインが壊れない。

---

## 実装チェックリスト（v11）

- [x] **Smooth path**: v10 と同様に **n_slices 回フルパイプライン**。3-slice + Z 補間は廃止（Z 方向の滑らかさを v10 と同等に保つ）。
- [x] **ステップ 3**: smooth 時は `resize_annotation_smooth(ann_slice_filtered, (scaled_h, scaled_w), sel_ids)` に差し替え。
- [x] **ステップ 7**: match_input + smooth 時は `resize_annotation_smooth(crop_filtered, (out_h, out_w), sel_ids)` に差し替え。
- [x] ワープ・crop・`state.volume_annotation`・`_show_layers()` は従来どおり。Affine/Nonlinear に影響なし。

---

## まとめ

- **変更箇所**: Smooth contours ON かつ match_input のとき、ステップ 3 と 7 のリサイズを `resize_annotation_smooth` に差し替え。Z は n_slices 回ループ（v10 同等）。
- **方法**: selected でフィルタしたラベルを `resize_annotation_smooth` でリサイズ（per-ID float → INTER_LINEAR → argmax）。
- **契約**: 幾何・型・分岐・後続処理は現状のまま。Z 方向の滑らかさは v10 と同等で、XY 輪郭だけが滑らかになる。
