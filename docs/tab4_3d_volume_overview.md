# Tab 4「3D Volume」作成の全容

## 目的

**アトラス注釈 3D** を、Composite（＝Target＋Input の配置）と同じ幾何で **Z 方向に複数スライス分サンプリング**し、  
**1 本の 3D ラベル Volume** `(n_slices, out_h, out_w)` として組み立てる。

- 入力: アトラス注釈 3D、Tab 1 の Affine、Tab 2 の Markers（任意）、Tab 0 の Composite／Input 情報。
- 出力: `state.volume_annotation`（int32 ラベル）＋ Napari の「3D Volume」レイヤー。任意で NRRD/NPZ 保存。

---

## 1. ユーザーが設定するもの（Tab 4 UI）

| 項目 | 意味 |
|------|------|
| **Z top / Z target / Z bottom** | アトラス voxel Z で、サンプリングする範囲の上・基準・下。 |
| **Auto-compute from Input Metadata** | Tab 0 の Composite で得た「matched→top/bottom の距離 (µm)」をアトラス解像度で voxel に換算し、Z top/mid/bot と **Interpolation slices** を一括設定。 |
| **Invert Z** | 上/下の対応を反転（サンプリングを bottom→top にする）。 |
| **Interpolation slices** | 出力 Volume の **Z 枚数** n_slices。Auto なら Input の Z 枚数に合わせる。 |
| **Smooth contours** | ON のとき、選択領域だけ残し、リサイズを「per-ID float → INTER_LINEAR → argmax」で滑らかにする（Tab 3 で領域選択必須）。 |
| **Build 3D Volume** | 上記を元に `_build_volume()` を実行。 |

---

## 2. 出力 shape の決まり方

- **Input あり ＋ Composite あり**  
  → **match_input = True**  
  → 出力は **Input と同じ (n_slices, in_h, in_w)**。  
  - 内部では Composite 座標で `(comp_h, comp_w)` のキャンバスを使い、Input のフットプリント `[cr0:cr1, cc0:cc1]` で crop してから `(in_h, in_w)` にリサイズ。
- **Composite のみ**  
  → 出力は `(n_slices, comp_h, comp_w)`。crop なし。
- **Composite なし**  
  → 出力は `(n_slices, ny_atlas, nx_atlas)`（アトラス 1 スライスと同じ解像度）。

---

## 3. Z のサンプリング

- `z_values = np.linspace(z_top, z_bot, n_slices)`（Invert Z 時は `z_bot → z_top`）。
- **各 z_values[i]** に対して 1 枚の 2D スライスを生成し、`volume[i]` に格納。  
→ 結果として **n_slices 枚の 2D を積んだ 3D Volume** になる。

---

## 4. 1 スライスあたりの処理（_compute_one_slice）

各 Z 値 `zv` に対して、次のパイプラインを 1 回ずつ実行する（並列はスライス単位）。

```
1) extract_slice (Affine)
   - アトラス注釈 3D から、affine の回転・scale・pos_x, pos_y はそのままで
     pos_z = zv とした 2D スライスを抽出。
   - scipy.ndimage.map_coordinates, order=0。
   - 出力: (ny_atlas, nx_atlas) のラベル画像。

2) Y 反転
   - ann_slice[::-1, :] で画像座標を Tab 1 と同じ向きに合わせる。

3) リサイズ（composite スケールへ）
   - display_scale に従い (scaled_h, scaled_w) にリサイズ。
   - Smooth ON: 選択領域だけ残し resize_annotation_smooth（per-ID float → INTER_LINEAR → argmax）。
   - Smooth OFF: cv2.resize INTER_NEAREST。

4) キャンバス配置（composite ありの場合）
   - (comp_h, comp_w) のキャンバスに、offset_x, offset_y で配置。
   - Tab 1 の「アトラススライスを composite に載せる」の同じロジック。

5) 非線形ワープ（markers がある場合）
   - NonlinearTransform.apply_warp（Delaunay + cv2.remap, INTER_NEAREST）。
   - Tab 2 で定義したマーカーに合わせて変形。

6) Input 一致時のみ: crop ＋ 最終リサイズ
   - 領域 [cr0:cr1, cc0:cc1] を crop（Input の composite 上フットプリント）。
   - (crop_h, crop_w) → (out_h, out_w) = (in_h, in_w) にリサイズ。
   - Smooth ON: 選択領域だけ残し resize_annotation_smooth。
   - Smooth OFF: cv2.resize INTER_NEAREST。

7) この 2D スライスが volume[i] になる。
```

---

## 5. 並列化

- **スライス単位**で `ThreadPoolExecutor` を使用。
- `max_workers = min(n_slices, os.cpu_count() or 4)`。
- 各スライスは独立なので、完了順に `volume[idx]` へ書き込む。

---

## 6. データの流れ（概念）

```
Atlas annotation (Z,Y,X)
        │
        ▼
  z_values = [z_top … z_bot]  (n_slices 個)
        │
        ├─► 各 zv ─► extract_slice(pos_z=zv) ─► (ny_atlas, nx_atlas)
        │                    │
        │                    ▼
        │               Y 反転 → リサイズ(display_scale) → (scaled_h, scaled_w)
        │                    │
        │                    ▼
        │               キャンバス配置 (comp_h, comp_w)  [composite あり時]
        │                    │
        │                    ▼
        │               apply_warp [markers あり時]
        │                    │
        │                    ▼
        │               crop [match_input 時] → リサイズ → (out_h, out_w)
        │                    │
        │                    ▼
        │               slice_2d → volume[i]
        │
        ▼
  volume = (n_slices, out_h, out_w) int32
        │
        ▼
  state.volume_annotation に格納 → Napari「3D Volume」レイヤー更新
```

---

## 7. 他タブとの関係

- **Tab 0**: Composite／Input の有無と shape、input_offset_px / input_scale、Z 距離（dist_to_top_um, dist_to_bottom_um）→ 出力 shape と Z 範囲の自動計算に利用。
- **Tab 1**: affine（pos_x, pos_y, pos_z, 回転, scale, offset, display_scale）→ extract と配置の基準。
- **Tab 2**: markers → 各スライスに同じ 2D ワープを適用。
- **Tab 3**: selected_region_ids → Smooth contours ON 時に使用（選択領域のみ残して滑らかリサイズ）。

---

## 8. 保存

- **Save as NRRD**: `state.volume_annotation` をそのまま NRRD で保存（nrrd ライブラリがあれば）。
- **Save as NPZ**: `volume=state.volume_annotation` のみ圧縮保存。  
  （Overlay 用の region_mask_3d / input_3d は Tab 5 Overlap の「Save 3D as NPZ」で別途保存。）

---

## 9. まとめ

- **3D Volume** = アトラス注釈を **Affine（＋任意で Nonlinear）で 2D スライスにし、その 2D を Z 方向に n_slices 枚並べた 3D ラベル**。
- Z は **アトラス voxel Z** を `z_top～z_bot` で線形サンプリング。
- **Input 一致モード**では、Composite 上での Input の位置・大きさに合わせて crop し、**Input と同じ (nz, h, w)** の Volume にしている。
- スライスごとの処理は **Tab 1/2 の 2D パイプライン（extract → 反転 → リサイズ → 配置 → warp → crop/resize）を Z ごとに繰り返したもの**で、並列化はスライス単位のみ。
