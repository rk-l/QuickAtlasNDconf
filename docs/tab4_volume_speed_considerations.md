# Tab 4（3D Volume）作成の高速化検討

## 現状

- **スライス並列**: `ThreadPoolExecutor` で各 Z スライスを並列計算（`_compute_one_slice`）。コア数に応じて短縮済み。
- **1 スライスあたりの処理**:  
  `extract_slice` → Y 反転 → リサイズ（smooth 時は `resize_annotation_smooth`）→ キャンバス配置 → **warp** → crop → 最終リサイズ。

## ボトルネック候補

| 処理 | 内容 | 備考 |
|------|------|------|
| `extract_slice` | `map_coordinates` で 2D スライス 1 枚取得 | スライスごとに 1 回呼び出し |
| `resize_annotation_smooth` | 領域数だけ `cv2.resize` + argmax | 領域数が多いと重い |
| `apply_warp` | `build_remap`（Delaunay + 三角形ループ）＋ `cv2.remap` | **map_x/map_y は全 Z で同一** |
| その他 | キャンバス配置・crop・最終 resize | 軽い |

---

## 案 1: extract_slice のバッチ化（効果: 中〜大）

- **内容**: 全 Z について、同じ affine（回転・scale）で `pos_z` だけ変えた座標をまとめ、**1 回の `map_coordinates`** で取得。
- **方法**: `affine.py` に `extract_slices_batch(volume, base_params, z_values, output_shape)` を追加。  
  座標を `(3, n_slices*ny*nx)` に組み、`map_coordinates(volume, coords, ...)` で一括取得 → `(n_slices, ny, nx)` に reshape。
- **効果**: ループと `map_coordinates` 呼び出しが 1 回になり、キャッシュ効率も期待できる。並列ワーカーには「Z ごとのスライス」を渡すだけにできる（extract はメインで一括、その後の resize/warp/crop は既存の並列のまま）。
- **注意**: メモリが一瞬増える（全スライス分の座標＋結果）。atlas が大きくなければ問題になりにくい。

---

## 案 2: warp の map_x/map_y を 1 回だけ計算（効果: 中）

- **内容**: markers ありの場合、`(comp_h, comp_w)` 用の **map_x, map_y は全 Z で同じ**なので、メインで 1 回だけ `build_remap` し、ワーカーには `(map_x, map_y)` を渡す。ワーカー内では `cv2.remap(slice, map_x, map_y)` のみ実行。
- **方法**: `_compute_one_slice` の引数に `warp_map_xy: Optional[Tuple[np.ndarray, np.ndarray]]` を追加。`None` なら従来どおり `apply_warp`、渡されていれば `remap` のみ。
- **効果**: `build_remap`（Delaunay + 三角形ループ）が n_slices 回 → 1 回になる。markers を使うケースで効く。

---

## 案 3: resize_annotation_smooth の領域ループ並列化（効果: 小〜中）

- **内容**: `resize_annotation_smooth` 内の「領域ごとの `cv2.resize`」を、`ThreadPoolExecutor` などで並列化。
- **効果**: 選択領域数が多いときに短縮。スライス並列と併用可能。
- **注意**: スライス並列と二重にするとスレッド数が増えすぎるので、領域並列は「スライス並列をやめて 1 スライスずつ」のときか、あるいはスライス並列のワーカー内で「領域だけ並列」にするか、どちらかにする必要がある。

---

## 案 4: ProcessPoolExecutor（効果: 要計測）

- **内容**: スライス並列を `ThreadPoolExecutor` ではなく `ProcessPoolExecutor` にする。
- **効果**: GIL を避けられるが、atlas / markers のシリアライズコストが大きいと遅くなる可能性。
- **推奨**: まず案 1・2 を試し、まだ遅い場合にプロファイリングしてから検討。

---

## 案 5: 回転・グリッドの再利用（効果: 小）

- **内容**: `extract_slice` 内で、回転行列 R と u, v、meshgrid は Z に依存しない。`pos_z` が変わるだけなので、座標の Z 成分だけ `pos_z + (定数)` で更新できる。バッチ化（案 1）をやるなら、その中で自然に再利用される。

---

## 推奨する優先順位

1. **案 2（warp の map 1 回）**: 実装が軽く、markers 使用時に確実に効く。
2. **案 1（extract バッチ）**: 変更はやや多いが、extract が重い場合に効果が大きい。
3. **案 3（smooth 内の領域並列）**: 領域数が多いときのオプション。スレッド数の設計に注意。

案 1 と 2 は同時に導入可能。案 3 は「スライス並列はそのまま、smooth 内だけ並列」にすると、コア数×領域数までスレッドが増えるので、max_workers を抑えるか、smooth 時はスライス並列の max_workers を減らすなどの調整が考えられる。
