# QuickAtlas v12 — ワークフローと改善提案

> **2026-08-19 時点で記述が古い。** 現行点検と提案は [`v12_functionality_review.md`](./v12_functionality_review.md) を正とする（Tab 4/5 リネーム・pytest 追加などは本ファイルの「未対応」と食い違う）。


## 1. ワークフロー概要

QuickAtlas は Napari ベースの脳アトラス位置合わせツール。**1つの ProjectState** を全タブで共有し、**0 → 1 → 2 → 3 → 4(3D Volume) → 5(Overlap) → 6(PVcount)** の順でデータが流れる。

### データフロー図（概念）

```
[Tab 0] Target (2D) + Input (3D Z-stack) .nd2
    → composite_rgb, composite_gray, input_mask, input_z_index, Zメタデータ
    → 必要に応じて _markers.json / _affine.json を自動ロード

[Tab 1] Affine
    → atlas (template + annotation) + AffineParams (pos, rot, scale, offset)
    → atlas_template_slice, atlas_annot_slice (composite 解像度で表示)
    → 保存: _affine.json

[Tab 2] Nonlinear
    → markers (source/target 対応点) + NonlinearTransform
    → warped_template, warped_annotation
    → 保存: _markers.json (affine 含む)

[Tab 3] Regions
    → warped_annotation (or atlas_annot_slice) を composite 空間に
    → selected_region_ids, region_mask
    → 自動保存: _markers.json (Tab2 と同じ形式)

[Tab 4 UI: "4. 3D Volume"] (実装: Tab5Volume)
    → AffineParams + markers で全 Z スライスに affine + warp 適用
    → volume_annotation (3D int32)
    → Smooth contours オプション (resize_annotation_smooth)

[Tab 5 UI: "5. Overlap"] (実装: Tab4Overlap)
    → 2D: region_mask と input_mask のオーバーラップ
    → 3D: volume から領域を Input Z-stack 空間にマッピング → overlay
    → エクスポート: overlay.npz

[Tab 6] PVcount
    → マスク (.npy) + overlay.npz → 領域ごとのセル数
    → オントロジーでラベル表示、CSV エクスポート
```

### 状態の置き場所（ProjectState）

| 用途 | 主な属性 |
|------|----------|
| Tab 0 | target_image, input_image, composite_*, input_mask, input_z_index, paths, meta |
| Tab 1 | atlas, affine, atlas_template_slice, atlas_annot_slice |
| Tab 2 | markers, warped_template, warped_annotation |
| Tab 3 | selected_region_ids, region_mask |
| Tab 4 Overlap | overlap_mask, cropped_input |
| Tab 5 Volume | volume_annotation |
| Tab 6 | pvcount_counts (表示用) |

シグナル: `composite_changed`, `atlas_slice_changed`, `warp_changed`, `affine_changed`, `markers_changed`, `regions_changed`, `overlap_changed`

---

## 2. 改善提案

### 2.1 タブ名とファイル名の対応（優先: 高）

**現状**: UI では「4. 3D Volume」「5. Overlap」だが、実装は `Tab5Volume` / `Tab4Overlap` で逆。

```python
# app.py 現状
self.tab4_volume = Tab5Volume(...)   # 変数名が tab4、クラスは Tab5
self.tab5_overlap = Tab4Overlap(...)
```

**提案**:
- **A)** ファイル・クラス名を UI 順に揃える: `tab4_volume.py` (Tab4Volume), `tab5_overlap.py` (Tab5Overlap)。既存の tab4_overlap.py / tab5_volume.py は中身を入れ替えず「名前変更＋中身はそのまま」で移行。
- **B)** あるいは「論理順（処理順）」と「表示順」を分けて、`docs/` に一覧表を書く。コード上は `TAB_ORDER = [(Tab0Composite, "0. Composite"), (Tab5Volume, "4. 3D Volume"), (Tab4Overlap, "5. Overlap"), ...]` のようにリストで管理し、タブ追加・並び替えを一箇所にする。

どちらかを選び、README かこの doc に「タブ一覧（表示名 ⇔ ファイル）」を書いておく。

---

### 2.2 プロジェクト単位の保存・読込（優先: 高）

**現状**: 各タブごとに `_affine.json`, `_markers.json` を Input ファイルの横に保存。一括の「プロジェクト」としての保存はない。

**提案**:
- 単一のプロジェクトファイル（例: `*.quickatlas` または `project.json`）に
  - パス: target_path, input_path, ccf_path
  - affine, markers, selected_region_ids（オプションで volume のメタのみ）
  をまとめて保存。
- 「Open Project」で一括復元し、Tab 0 で target/input を再ロードしたうえで affine/markers を適用。
- 既存の `_markers.json` / `_affine.json` は「Input に紐づくサイドカー」として残し、プロジェクト未使用時も互換を保つ。

---

### 2.3 ProjectState の分割（優先: 中）

**現状**: 一つの `ProjectState` に全タブのデータが入っている。

**提案**:
- ドメインごとに分割する（例: `CompositeState`, `AtlasState`, `RegistrationState`, `PvcountState`）。
- `ProjectState` はそれらを保持し、必要なら `state.composite.target_path` のようにアクセス。シグナルは各サブステートまたは ProjectState の窓口で emit。
- 効果: タブ間の依存が明確になり、テスト・リファクタがしやすい。

---

### 2.4 エラーハンドリングとログ（優先: 中）

**現状**:
- Tab 0 の `_do_load_input` 内で `_markers.json` 読込時に `except Exception: pass` で握りつぶしている。
- 失敗時、ユーザーに理由が伝わらない。

**提案**:
- 読込失敗時は `except Exception as e` でログ（`self._log(...)` や `logging`）に書き、必要なら「パラメータの自動読込に失敗しました: {e}」とラベルに表示。
- ファイルが無い・JSON が壊れている・必須キーがない、などは可能なら個別に捕捉してメッセージを分ける。

---

### 2.5 pvcount モジュールのパス（優先: 中）

**現状**: `tab6_pvcount.py` で `Path(__file__).resolve().parents[3]` でリポジトリルートを決め、`pvcount` を import。

**提案**:
- 設定ファイル（例: `config.json`）や環境変数（例: `QUICKATLAS_PVCOUNT_PATH`）で `pvcount` のパスを上書き可能にする。
- 未設定時だけ `parents[3]` のフォールバックを使う。v12 を別ディレクトリにコピーしても動くようにする。

---

### 2.6 リージョン名表示レイヤー名の一元化（優先: 低）

**現状**: `app.py` の `_on_cursor_position` でレイヤー名のリストがハードコード:  
`("Region IDs 3D", "3D Volume", "Annotation", "PVcount Overlay")`。

**提案**:
- レイヤーに `metadata` で `region_id_key` のようなフラグを持たせ、そのフラグがあるレイヤーだけ「At cursor」の候補にする。
- あるいは設定で「リージョン表示に使うレイヤー名」のリストを渡せるようにする。新規レイヤーを足したときに app.py を触らなくて済む。

---

### 2.7 CLI の拡張（優先: 低）

**現状**: `main.py` は `--ccf`, `--target`, `--input` のみ。

**提案**:
- `--affine`, `--markers` を追加し、起動時に指定した JSON を読んで state に適用する。
- 既存の「Input の横の _markers.json を Tab 0 で読む」動きと役割を分ける（バッチ・自動化用）。

---

### 2.8 テストと CI（優先: 中）

**現状**: `test.py`, `smooth_mask_test.py` はあるが、pytest や CI の記述は見当たらない。

**提案**:
- `transforms/affine`, `transforms/nonlinear`, `utils/io`, `utils/smooth_resize` に対してユニットテストを追加。
- `pytest` で実行し、GitHub Actions 等で CI を回す。リグレッション防止とリファクタの安全性向上。

---

### 2.9 依存関係のピン（優先: 低）

**現状**: `requirements.txt` でバージョンが固定されていない可能性がある。

**提案**:
- `pip freeze` や `pip-tools` で主要バージョンをピンし、再現ビルドがしやすいようにする。

---

## 3. 実装時の注意（v12 で変更する場合）

- **既存ワークフローを壊さない**: 特に Tab 4/5 の「2D Overlap → 3D Volume → 3D Overlay → NPZ」と PVcount の連携は、データ形式を変えずに改善する。
- **後方互換**: 既存の `_markers.json` / `_affine.json` は引き続き読めるようにする。
- **ドキュメント**: 変更したら `docs/` と README を更新し、タブ順・ファイル名・プロジェクト保存形式を明記する。

---

## 4. まとめ

| 項目 | 内容 |
|------|------|
| コピー | v11 → v12 を実施済み。v12 の `run.sh` は "v12" に変更済み。 |
| ワークフロー | 0: Composite → 1: Affine → 2: Nonlinear → 3: Regions → 4: 3D Volume → 5: Overlap → 6: PVcount。ProjectState とシグナルで連携。 |
| 最優先改善 | タブ名とファイル名の対応明確化、プロジェクト単位の保存・読込。 |
| 次点 | ProjectState 分割、エラー表示、pvcount パス設定、テスト追加。 |
