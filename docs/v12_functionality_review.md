# QuickAtlas v12 機能点検と改善提案書

- 点検日: 2026-08-19
- 対象: `v12/` 現行コード（UI 7タブ、core、pvcount 連携、docs、tests）
- 目的: 公開ワークフローとして使えるかを確認し、次に直すべき点を優先度付きで提案する
- 本ドキュメントは実装依頼ではない。承認後に着手する想定。

旧提案 `docs/workflow_and_improvements.md` は **v11 時点の記述が残っており現状と食い違う**。以降はこの文書を正とする。

---

## 1. 総合判定

パイプライン **0 Composite → 1 Affine → 2 Nonlinear → 3 Regions → 4 3D Volume → 5 Overlap → 6 Count** は一通り揃っており、v11 からの実機能追加（10 µm アトラス、warp マップ再利用、絶対 Z マッピング、PVcount の強度/サイズ/dim-slice フィルタ、検証 PNG）もコード上は存在する。

一方で、**ユーザーが UI を見た通りに動かない箇所**（チェックしても無視される、Apply しないと効かない、マーカー未適用のまま Volume を建てる）が複数あり、論文用カウントではサイレント誤差になりうる。ドキュメント（README / 旧改善提案）はコードより遅れている。

| 観点 | 判定 |
|------|------|
| 主要ワークフローの存在 | 可。7タブは UI 順とクラス名が一致 |
| データ正確性 | 条件付き可。下記 P0 を先に潰すこと |
| 再現性（保存・再開） | 弱い。サイドカー JSON のみ、プロジェクト一括なし |
| 失敗時のフィードバック | 弱い。握りつぶし・print のみが残る |
| テスト | 部分的。affine / warp-smooth / smooth-resize のみ。IO・Volume・Overlap・PVcount は未カバー |
| ドキュメント | 要更新。README の Tab 1/3 記述が実 UI と不一致 |

---

## 2. タブ別機能点検

### Tab 0 Composite — 実装済み

- Target / Input 読込（ND2 以外の tif/png も可）、Channel、CLAHE、Create Composite、Z メタデータ、`_markers.json` / `_affine.json` 自動読込
- 自動読込失敗はログに出る（旧「`except: pass`」は解消）

残課題: ボタン表記が「.nd2」固定。CLAHE/Channel は再ロードしないと効かない。Z メタ欠落時は距離 0 になり、Tab 4 Auto-Z が失敗する。

### Tab 1 Affine — 実装済み（README 過大）

- 位置・回転・スケール・オフセット、テンプレート切替、Save/Load
- README 記載の **Match input Z** と **hemisphere flip** は **無い**。Auto-Z は Tab 4。Y 反転はハードコード

### Tab 2 Nonlinear — 実装済み（状態同期に穴）

- 対応点配置、Apply Warp、Save/Load
- **Apply Warp 前は `state.markers` が更新されない**。このまま Tab 4 に進むと古い（または空の）マーカーで volume が建つ

### Tab 3 Regions — 実装済み（README 過大）

- 現在スライス上の ID 一覧から選択、Annotation / Region Mask
- README の「オントロジー **ツリー**」ではない。flat list
- warp / affine 変更後もリストは自動更新されない（`_on_warp_changed` が `pass`）
- 選択 ID は JSON に保存されない

### Tab 4 3D Volume — 実装済み（サイレント無効あり）

- Full Sample / 3-Slice Preview、Smooth contours、10 µm、Morphology、Auto-Z、Invert Z、NRRD/NPZ 保存、スレッド並列、warp マップ再利用
- **Smooth は Input 解像度一致時だけ有効**（チェックしても無視されうる）
- **Morphology は `sel_ids` があるときだけ**。Full Sample で領域未選択だと Morph が無視される
- 3-Slice Preview は速度用。Tab 5 は絶対 Z マッピングを使わない

### Tab 5 Overlap — 実装済み

- 2D overlap、3D Extract、スムージング、XY/Z オフセット、`*_overlay.npz` 自動保存
- `z_ref_um == 0.0` を「メタデータ無し」とみなす。実ステージ Z が 0 µm だと index マッピングに落ちる
- オフセット変更後、自動保存済み NPZ は古いまま（再 Save が必要）
- `overlap_changed` シグナルにリスナーが無い

### Tab 6 Count (PVcount) — 実装済み（UX 罠あり）

| 機能 | 状態 |
|------|------|
| 領域カウント + CSV | あり。サマリ / per-cell、自動保存 |
| 局所コントラスト（強度）フィルタ | あり。**Apply 必須**。チェックだけではファイル側マスクを使う |
| インスタンス最小ボクセル除外 | あり。プレビュー / 保存 / カウント時 in-memory |
| dim-slice 除外 | あり |
| Napari 3D 表示 | あり（Input / Region mask / Masks） |
| 検証 PNG パック | あり。**デフォルト OFF** |
| レイヤー削除（PVcount / 非 PVcount） | あり |

残課題: import 失敗メッセージが常に generic（モジュール変数 `_PVCOUNT_IMPORT_ERROR` を見ていない）。`PVcount Overlay` レイヤーは作られないため、カーソルの `count=` は死んでいる。`pvcount` パスは `parents[3]` 固定。

---

## 3. 旧提案の消化状況

`docs/workflow_and_improvements.md` の項目:

| 旧項目 | 現状 |
|--------|------|
| 2.1 タブ名とファイル名の逆転 | **対応済み**。`Tab4Volume` / `Tab5Overlap` |
| 2.2 プロジェクト単位の保存 | **未対応** |
| 2.3 ProjectState 分割 | **未対応**（必須ではない） |
| 2.4 エラーログ | **部分対応**。Tab 0 はログ。IO メタデータ・Tab 6 ontology はまだ握りつぶし |
| 2.5 pvcount パス設定 | **未対応** |
| 2.6 リージョンレイヤー metadata | **部分対応**。`is_region_id_layer` あり。フォールバック名と未作成レイヤーが残る |
| 2.7 CLI `--affine` / `--markers` | **未対応** |
| 2.8 テストと CI | **部分対応**。pytest 3 ファイル。CI なし |
| 2.9 依存ピン | **未対応**。加えて `nrrd` と `pynrrd` の取り違えリスク |

v12 で既に入っている品質修正（`v12/tasks/todo.md`）: Tab5 の `vol_matches_input_xy`、Tab4 dilate の非選択ラベル保持、Z フィールド reset、annotation int32、spinbox 初期値、マーカー Save 前 sync などは **完了済み**。再提案しない。

---

## 4. 改善提案

方針: **カウント結果を黙って壊す経路を先に塞ぐ**。保存形式の刷新や ProjectState 分割は後回し。

### P0 — データ正確性 / サイレント無効

#### P0-1. Tab 2 マーカーを操作時点で state に同期する

- 現状: 点を置いただけでは `state.markers` が空/古い。Tab 4 は Apply Warp なしでも `state.markers` を読む
- 提案: 点の追加・移動・削除で `_sync_markers_from_layers` を呼ぶ。Tab 4 Build 時に「未 Apply のマーカー N 組」を警告するか、Build 前に自動 sync + 確認ダイアログ
- 効果: 位置合わせなし volume の誤生成を防ぐ

#### P0-2. Tab 4 の Smooth / Morphology が無視されるとき UI で明示する

- Smooth: `match_input` でないと無効
- Morph: `sel_ids` が空（Full Sample かつ領域未選択）だと無効
- 提案: 無効条件ならチェックを disable するか、Build ログに `Smooth ignored: ...` を必ず出す。ガード文面の「Tab 1 — Update Slice」も実ボタン名に直す

#### P0-3. 強度フィルタは「チェック = 適用済み結果を使う」ではなく、Run 時に計算する

- 現状: チェック ON でも `_masks_for_count` が無いと生マスクでカウント
- 提案: Run count 時、チェックが ON なら Apply 相当を内部実行。未計算ならダイアログで止める、のいずれか一方に統一
- 効果: 「フィルタしたつもり」の過大カウントを防ぐ

#### P0-4. Tab 5 の Z=0 µm センチネルをやめる

- 現状: `z_ref_um != 0.0` が絶対 Z の条件。本物の 0 µm が index マッピングになる
- 提案: `has_z_metadata: bool` を ProjectState に持つ。0 は合法値

#### P0-5. オフセット変更後の NPZ を stale 扱いにする

- 現状: Extract 直後に auto-save。その後の XY/Z オフセットは viewer のみ更新
- 提案: オフセット変更で「未保存」バッジを出し、Tab 6 へ進む前に Save を促す。またはオフセット確定時に NPZ を書き直す

#### P0-6. 3-Slice Preview の用途を UI 上で制限する

- Preview volume は補間であり、Tab 5 は絶対 Z を使わない
- 提案: Preview のまま Extract するとき確認ダイアログ。「論文用カウントは Full Sample」をガードに明記

### P1 — ワークフロー再現性 / UX

#### P1-1. プロジェクトファイル（単一 JSON）

- 含める: target/input/ccf パス、affine、markers、selected_region_ids、Tab 4 Z 範囲とオプション、Tab 5 オフセット
- 含めない（巨大）: volume / overlay 本体。パス参照で足りる
- 既存 `_markers.json` / `_affine.json` はサイドカーとして残す（後方互換）

#### P1-2. Tab 3 を warp に追従させ、選択を保存する

- `_on_warp_changed` で Annotation を再構築、または「古い」バッジ
- `selected_region_ids` を markers JSON またはプロジェクトファイルへ

#### P1-3. Volume の無効化

- affine / markers / regions が変わったら `volume_annotation` を stale にし、Tab 5 に警告
- シグナル未接続が原因の「古い volume で overlay」を防ぐ

#### P1-4. PVcount カーソル表示と import エラー

- `PVcount Region Mask 3D` に `is_region_id_layer` を付ける
- 存在しない `PVcount Overlay` への依存をやめる
- `_PVCOUNT_IMPORT_ERROR` をモジュール変数から表示する

#### P1-5. `pvcount` パス

- 環境変数 `QUICKATLAS_PVCOUNT_PATH`、未設定時のみ `parents[3]`
- コメントの「sibling of v10」を削除

#### P1-6. ドキュメント同期（実装より先でも可）

README から削除または訂正:

- Tab 1 の Match input Z / hemisphere flip / AP-DV-ML 表記
- Tab 3 の ontology tree
- CCF の Nissl ファイル名（実体は `ara_nissl_25.nrrd` + `average_template_25.nrrd`）
- Tab 6 の検証 PNG「常に保存」印象（モジュール docstring も）

`docs/smooth_contours_implementation.md` の「Preview 廃止・warp は NEAREST のみ」も現行と矛盾。

### P2 — 保守・性能・依存

#### P2-1. テスト拡充（CI は任意）

優先ユニット:

1. Overlay 絶対 Z 式（invert / preview ガード / `z_ref=0`）
2. `ImageIO` の Z フォールバックと uint8 stretch の文書化テスト
3. `AffineParams` JSON round-trip
4. pvcount majority assignment（sibling パッケージ）

ルートの `test.py` / `smooth_mask_test.py` はデスクトップスクショ依存で製品テストではない。隔離または削除候補。

#### P2-2. `requirements.txt` の `nrrd` → `pynrrd`

PyPI の `nrrd` は別物。README は pynrrd。再現インストールが壊れうる。`pytest` も requirements に入れる。バージョン上限は必要になったら。

#### P2-3. CLI `--affine` / `--markers`

バッチ・再解析用。Tab 0 のサイドカー自動読込とは役割を分ける。

#### P2-4. Volume 高速化（任意）

`docs/tab4_volume_speed_considerations.md` の案 1（`extract_slices_batch`）は未実装。マップ再利用（案 2）は済み。Full Sample が遅い場合のみ。

#### P2-5. ProjectState 分割

今はやらない。タブ追加が続くまでは単一 QObject の方が追いやすい。P1-1 のプロジェクトファイルで境界がはっきりしてからでよい。

---

## 5. 推奨実装順

1. **P0-1, P0-2, P0-3**（マーカー同期、無視の明示、強度フィルタの意味統一）— カウント誤り直結
2. **P0-4, P0-5, P0-6**（Z センチネル、NPZ stale、Preview 警告）
3. **P1-4, P1-5, P1-6**（小さい修正 + ドキュメント。リスク低）
4. **P1-1, P1-2, P1-3**（保存・無効化。仕様を先に固める）
5. **P2** は余裕と回帰の必要性に応じて

後方互換: `_markers.json` / `_affine.json` / overlay NPZ のキー（`input_3d`, `region_mask_3d`）は変えない。

---

## 6. 点検で確認した「壊れていない」もの

再実装しないこと。

- Tab 4/5 のクラス名と UI 順
- warp マップの一度計算して全 Z に再利用
- Tab 5 `vol_matches_input_xy`（input 解像度 volume を composite 座標で切らない）
- dilate 時の非選択ラベル保持
- 検証 PNG のデフォルト OFF
- 最小ボクセル除外の in-count オプション
- Napari 3D スタック表示と PVcount / 非 PVcount レイヤー削除
- `is_region_id_layer` metadata（フォールバック名は残っているが方向は正しい）
