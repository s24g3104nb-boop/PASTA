"""cmd.exe が読む文字と、Python が表示する日本語を分けて確認する。"""
import os
from pathlib import Path
import site
import subprocess
import sys
import venv

import pytest


ROOT = Path(__file__).resolve().parents[2]
SUPPORT = ROOT / 'packaging/windows'


def test_batch_files_do_not_depend_on_console_code_page():
    scripts = [*ROOT.glob('*.bat'), *SUPPORT.glob('*.bat'), ROOT / 'pasta_weight_app_v2/start_windows.bat']
    assert len(scripts) == 7
    for script in scripts:
        raw = script.read_bytes()
        assert raw.isascii() and raw.startswith(b'@echo off'), script
        assert b'chcp ' not in raw.lower(), script
    for script in ('setup_windows.bat', 'start_windows.bat'):
        assert b'set "PYTHONUTF8=1"' in (SUPPORT / script).read_bytes()


def test_setup_and_lan_messages_are_readable_in_redirected_output():
    for mode, notice in (('--setup', 'セットアップが完了しました。'), ('--lan', 'LAN接続を有効にしますか？')):
        result = subprocess.run(
            [sys.executable, str(SUPPORT / 'verify_install.py'), '--source', mode],
            env=dict(os.environ, PYTHONUTF8='1'), capture_output=True, check=True, timeout=60,
        )
        assert notice in result.stdout.decode('utf-8')


@pytest.mark.skipif(os.name != 'nt', reason='Windowsのcmd.exeで起動とLAN接続のキャンセルを確認する')
@pytest.mark.parametrize('source', [True, False], ids=['source-lf', 'distribution-crlf'])
def test_cmd_lan_cancel_in_japanese_folder(tmp_path, source):
    root = tmp_path / '提出用 Pasta Lens'
    subprocess.run(
        [sys.executable, str(ROOT / 'tools/build_windows_pack.py'), '--output', str(root)],
        env=dict(os.environ, PYTHONUTF8='1'), check=True, timeout=60,
    )
    if source:
        # GitHubのソースZIPでは、Gitに保存されたLFのまま展開される場合がある。
        for path in [*ROOT.glob('*.bat'), *SUPPORT.glob('*.bat'), SUPPORT / 'verify_install.py', SUPPORT / 'launch_windows.py']:
            dest = root / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))

    # テスト環境のライブラリだけを参照し、依存関係を再ダウンロードしない。
    venv.EnvBuilder(system_site_packages=True).create(root / '.venv')
    env = dict(os.environ, PYTHONUTF8='0', PYTHONPATH=os.pathsep.join(site.getsitepackages()))
    result = subprocess.run(
        [os.environ['COMSPEC'], '/d', '/c', 'start_lan.bat'], cwd=root, env=env,
        input=b'N\r\n', capture_output=True, timeout=60,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'LAN接続を有効にしますか？'.encode('utf-8') in result.stdout
    assert b'localhost:8501' not in result.stdout
