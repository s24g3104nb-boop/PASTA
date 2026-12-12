# Pasta Lens の開発環境

一般向けアプリの起動ファイルは `app.py` です。Windowsで提出物を試すときは、リポジトリ直下の `setup_windows.bat` と `start_windows.bat` を使います。 [Windowsの起動手順](../README_JA.md) ／ [画面の操作手順](../docs/10_UI_FLOW.md)

## ソースから起動してテストする

リポジトリ直下で実行します。下の例はmacOS・Linux用です。Windowsでコマンドを実行するときは `.venv/bin/python` を `.venv\Scripts\python.exe` に読み替えてください。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r pasta_weight_app_v2/requirements-dev.txt
.venv/bin/python -m pytest -q pasta_weight_app_v2/tests/test_core.py
.venv/bin/python -m streamlit run pasta_weight_app_v2/app.py --server.address=127.0.0.1
```

研究用のテストや配布ファイルの検査も含める場合は、アプリを終了して次を実行します。

```sh
.venv/bin/python -m pip install -r pasta_weight_app_v2/requirements-research.txt
.venv/bin/python -m pytest -q pasta_weight_app_v2/tests pasta_weight_app_v2/experiments/research_tests tools/tests
```

## コードとデータの場所

| 場所 | 内容 |
| --- | --- |
| `app_runtime.py`、`ui_shell.py` | ホーム・記録・設定の切り替え |
| `capture_ui.py`、`sheetless_area.py`、`weight_bias.py` | 写真入力、広げた乾麺の面積からの重量換算、一般画面の暫定補正 |
| `measurement_ui.py`、`nutrition_state.py` | 測定結果の表示、栄養計算に使う重さと成分値の選択 |
| `diary_ui.py`、`meal_diary.py`、`finished_recipe.py` | 食事の日記、カレンダー、標準レシピの栄養計算 |
| `storage.py`、`operation_logs.py` | 測定履歴・製品情報の保存、操作ログ |
| `admin_app.py`、`experiments/` | 管理者向けの入り口と研究用の比較実験 |

直接起動時の既定保存先はこのフォルダーの `data/` です。Windows配布ZIPでは、起動スクリプトが配布フォルダー直下の `user_data/` を指定します。動作確認用のデータを分ける場合は、起動前に `PASTA_DATA_DIR` に別の空フォルダーを指定してください。両版とも、写真と記録は起動したPCに保存します。

管理者アプリには専用の保存先とパスワードを指定し、ループバックアドレスで起動します。研究用の登録写真には承認の手順があります。同梱の画像2枚は操作を試すためのCGです。 [管理者アプリの起動方法](../docs/43_LOCAL_VISION.md) ／ [実測試料と重量推定の制約](../docs/44_SHEETLESS_WEIGHT.md)
