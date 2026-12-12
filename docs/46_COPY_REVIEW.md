# Pasta Lens アプリの文章と提出資料の変更記録

教員向けの[動作確認手順](../README_FIRST.md)と、利用者向けの[画面付き操作ガイド](Pasta_Lens_Guide.pdf)を用意しました。提出用ZIPでは `README_まず最初に.txt` に両方の保存場所を記載しました。

## 操作に合わせて変えた表現

| 場面 | 変更前 | 変更後 |
| --- | --- | --- |
| ホーム | 乾麺を測定 | パスタの重さを測る |
| ホーム | 完成料理を記録 | 食事を記録する |
| 撮影ガイド | スマートフォンを背景と平行に構え、背景に対して垂直に撮ります。 | 斜めからだと奥の麺が小さく写ります。スマホは台と平行に構えます。 |
| 推定結果 | 面積からの推定重量 | 乾麺の重さ（推定） |
| 栄養計算 | 栄養計算に使う概算重量（g） | 栄養計算に使う重さ（g） |
| 写真の選び直し | もう一度撮影 | 別の写真で測る |
| 日記 | 食事記録を保存 | 日記に保存する |
| 保存完了 | 食事記録を保存しました。 | 日記に保存しました。 |
| 日記の保存に失敗 | 保存できませんでした。入力内容は残っています。保存先の空き容量や接続を確認し、もう一度保存してください。 | 日記に保存できませんでした。下書きは残っています。もう一度「日記に保存する」を押してください。 |
| 削除 | 削除を確定 | 日記から削除する |

[SmartHRとMicrosoftの指針](12_REFERENCE_LINKS.md)を参考に、ボタンだけで操作の結果が分かるか、失敗しても次に何をすればよいかを点検しました。画面を通して読むと、ホームと空の日記に同じ入力説明がありました。ホームでは写真がなくても記録できることを伝え、最近の食事の欄には保存後に何件並ぶかを示しました。

乾麺を撮る前には撮り方の図を、結果には「暫定補正として20 gを加えた値です。」を置きました。補正前の値は結果欄のヘルプで確認できます。乾麺だけの栄養と、具材も含めた料理全体、実際に食べた分を区別しました。日記では数値の表示桁を整え、スマートフォンのカレンダーでは食事の印で2桁の日付が隠れないように余白を調整しました。

一般画面で同じ撮影画面に進むボタンをまとめ、はかりの値はホームから直接入力できるようにしました。重さの推定方法と補正条件、栄養計算式、保存形式、操作ログ、管理者用の入り口は維持しました。過去の検証記録とAIを使った開発経緯も残しています。

## 動作確認

Linux、Python 3.12.14、Streamlit 1.66.1で実行しました。写真にはCGと合成画像を使い、測定と食事は試験用の保存先に記録しました。

| 確認した内容 | 結果 |
| --- | --- |
| Pythonの自動テスト | 742件成功。配布版を作り直した後、内訳のうちZIPの検査2件も再実行して成功 |
| 一般画面の写真操作と設定 | ChromiumでiPhone相当・Android相当の画面幅とPC幅を確認。写真の選択・差し替え、自動解析、9種類の配色と再読み込み後の設定を確認 |
| 日記とカレンダー | ブラウザで26項目成功。下書き、保存失敗からの再試行、編集・削除、日付の表示と選択を確認 |
| 管理者を含む統合試験 | 8件成功。明暗表示、手入力から料理計算、読み込めない写真、研究用の登録と重複防止などを確認 |
| 教員向けの操作 | 展開したZIPをPythonから起動。幅390 pxと1440 pxで一般的な乾麺100 gが371.0 kcalになり、日記とカレンダーに反映。トマトパスタの標準レシピで料理全体376.2 kcal、50%で188.1 kcalを確認 |
| 提出物 | ZIP内のファイルと照合表が一致。配布版の起動・保存テストは100 gあたり350 kcalのテスト用製品で成功。Markdownの相対リンク先と操作ガイドのA4表示も確認 |

Windows用のインストール指定はStreamlit 1.67.0です。Windowsでのバッチ実行、実機のカメラ、家庭内LAN接続、紙への印刷は未確認です。今回は実写の追加収集やモデル学習を行っていません。独立した試料による重量推定の誤差や、実際の料理写真を使った判定精度は未検証です。

## 実行した主なコマンド

ソース版のルートから実行しました。配布物の作成先は例として空の作業場所を指定しています。

```sh
.venv/bin/python -m pytest -q pasta_weight_app_v2/tests/test_core.py
.venv/bin/python -m pytest -q pasta_weight_app_v2/tests pasta_weight_app_v2/experiments/research_tests tools/tests
PASTA_PYTHON=.venv/bin/python node tools/check_final_photo_ui.cjs
node tools/check_mobile_ui.cjs
PASTA_TEST_PYTHON=.venv/bin/python node tools/browser_integration.cjs
.venv/bin/python tools/build_windows_pack.py --output ../work/release/Pasta_Lens_Windows
.venv/bin/python -m pytest -q tools/tests/test_windows_pack.py
.venv/bin/python tools/check_public_tree.py --history
git diff --check
```

展開先では、依存ライブラリを入れたPython 3.12を使って次の3つを実行しました。

```sh
python verify_install.py
python smoke_test.py
python launch_windows.py --no-browser
```

## 文章と画面を見直したときの変更ファイル一覧

文章と画面の見直しでは85ファイルを修正し、2ファイルを追加しました。下の一覧はその87ファイルです。Windows対応を含む提出版全体の差分は、ソース版で `git diff --name-status b25a62c g02-final` を実行すると確認できます。

### リポジトリ直下

- `README.md`
- `README_FIRST.md`
- `README_JA.md`
- `README_まず最初に.txt`

### `docs/`

- `01_PROJECT_BRIEF.md`
- `07_DEPLOYMENT_TROUBLESHOOTING.md`
- `10_UI_FLOW.md`
- `11_RISKS_LIMITATIONS.md`
- `12_REFERENCE_LINKS.md`
- `15_COOKING.md`
- `23_MOBILE_UI.md`
- `25_MEAL_DIARY.md`
- `36_MANUAL_WEIGHT_RECOVERY.md`
- `41_SINGLE_PHOTO_NEXT.md`
- `42_OPERATION_LOGS.md`
- `43_LOCAL_VISION.md`
- `44_SHEETLESS_WEIGHT.md`
- `45_FINAL_RELEASE.md`
- `46_COPY_REVIEW.md`（追加）
- `Pasta_Lens_Guide.pdf`（追加）

### `packaging/windows/`

- `README_JA.md`
- `SMARTPHONE_JA.md`
- `VALIDATION_JA.md`
- `launch_windows.py`
- `smoke_test.py`
- `verify_install.py`

### `pasta_weight_app_v2/`

- `README.md`
- `admin_access.py`
- `admin_app.py`
- `app.py`
- `app_runtime.py`
- `area_ui.py`
- `browser_controls.py`
- `capture_guide_ui.py`
- `capture_preflight_ui.py`
- `capture_ui.py`
- `cooking.py`
- `cooking_storage.py`
- `cooking_ui.py`
- `developer_ui.py`
- `diary_ui.py`
- `dish_vision_ui.py`
- `finished_recipe_ui.py`
- `history_actions.py`
- `history_ui.py`
- `home_ui.py`
- `ingredient_ui.py`
- `manual_weight_ui.py`
- `meal_diary.py`
- `meal_photos.py`
- `measurement_ui.py`
- `pasta_vision.py`
- `photo_guide.py`
- `photo_intake_ui.py`
- `photo_preview.py`
- `qc_editor.py`
- `research_collection_ui.py`
- `settings_ui.py`
- `training_ui.py`
- `ui_shell.py`
- `weight_bias.py`

### `pasta_weight_app_v2/components/browser_control/`

- `index.html`

### `pasta_weight_app_v2/experiments/`

- `area_proportion_ui.py`
- `practical_capture_ui.py`

### `pasta_weight_app_v2/tests/`

- `test_cooking.py`
- `test_cooking_ui.py`
- `test_diary_ui.py`
- `test_dish_model_fallback.py`
- `test_finished_recipe_ui.py`
- `test_history_search.py`
- `test_integration_nutrition.py`
- `test_integration_ui.py`
- `test_manual_weight.py`
- `test_mobile_shell.py`
- `test_operation_logs.py`
- `test_product_refresh.py`
- `test_safety.py`
- `test_sheetless_weight.py`
- `test_ui.py`
- `test_ui_polish.py`

### `pasta_weight_app_v2/ui/`

- `design.css`

### `tools/`

- `browser_integration.cjs`
- `build_windows_pack.py`
- `check_final_photo_ui.cjs`
- `check_mobile_ui.cjs`
- `check_real_photo_flow.py`
- `check_weight_flow.py`
