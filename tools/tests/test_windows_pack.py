from pathlib import Path
import sys,zipfile,hashlib,subprocess,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_windows_pack import inputs,build

ROOT=Path(__file__).resolve().parents[2]


def test_allowlist_excludes_private_data_and_only_synthetic_images():
    names=[p.as_posix() for p in inputs(ROOT)]
    assert not any('/data/' in p or '/models/' in p or p.endswith(('.sqlite3','.db','.jpg','.csv','.zip')) for p in names)
    assert {p for p in names if p.endswith('.png')}=={'pasta_weight_app_v2/sample_images/demo_spread_12.png','pasta_weight_app_v2/sample_images/demo_bundle_16.png'}
    assert not any({'tests','research_tests','__pycache__','user_data'} & set(Path(n).parts) for n in names)
    assert {'README_FIRST.md', 'README_まず最初に.txt', 'docs/10_UI_FLOW.md', 'docs/Pasta_Lens_Guide.pdf',
            '.streamlit/config.toml'} <= set(names)
    for required in ('app.py','storage.py','nutrition_state.py','standard_recipes.py','sheetless_area_v2.json','sheetless_area.py','manual_weight_ui.py','manual_measurement_storage.py','capture_guide_ui.py','research_collection_ui.py',
                     'components/browser_control/index.html','components/mask_brush/index.html'):
        assert 'pasta_weight_app_v2/'+required in names


def test_archive_hashes_assets_and_bat_contracts(tmp_path):
    archive=build(ROOT,tmp_path/'G02_Pasta_Lens_最終提出版')
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp_path/'unpack')
    pack=tmp_path/'unpack/G02_Pasta_Lens_最終提出版'
    model = 'pasta_weight_app_v2/sheetless_area_v2.json'
    assert json.loads((pack/'RELEASE_INFO.json').read_text(encoding='utf-8'))['model_files'] == [model]
    assert (pack/model).read_bytes() == (ROOT/model).read_bytes()
    for line in (pack/'MANIFEST_SHA256.txt').read_text(encoding='utf-8').splitlines():
        digest,relative=line.split('  ',1)
        assert hashlib.sha256((pack/relative).read_bytes()).hexdigest()==digest
    assert (pack/'docs/Pasta_Lens_Guide.pdf').read_bytes().startswith(b'%PDF-')
    inventory = (pack/'FILES.txt').read_text(encoding='utf-8').splitlines()
    assert sorted(inventory) == sorted(p.relative_to(pack).as_posix() for p in pack.rglob('*') if p.is_file())
    result=subprocess.run([sys.executable,'-X','utf8',str(pack/'verify_install.py')],capture_output=True,encoding='utf-8')
    assert result.returncode==0,result.stdout+result.stderr
    for name in ('setup_windows.bat','start_windows.bat','start_lan.bat'):
        raw=(pack/name).read_bytes()
        assert b'\r\n' in raw and not raw.startswith(b'\xef\xbb\xbf')
        assert raw.isascii() and b'setlocal' in raw
        assert b'\n' not in raw.replace(b'\r\n', b'')
    setup=(pack/'setup_windows.bat').read_text(encoding='utf-8')
    assert '-m venv ".venv"' in setup and '".venv\\Scripts\\python.exe" -m pip install' in setup
    start=(pack/'start_windows.bat').read_text(encoding='utf-8')
    assert '127.0.0.1' in start and 'choice /c YN' in start
    assert 'user_data' in start and 'verify_install.py' in start
    assert not (pack/'user_data').exists()
    # Use pip's real recursive reader so both layouts resolve nested -r paths.
    from pip._internal.req.req_file import parse_requirements
    from pip._internal.network.session import PipSession
    with PipSession() as session:
        source=[r.requirement for r in parse_requirements(str(ROOT/'packaging/windows/requirements.txt'),session=session)]
        packaged=[r.requirement for r in parse_requirements(str(pack/'requirements.txt'),session=session)]
    assert source == packaged
    assert 'streamlit>=1.49,<2' in source and 'streamlit==1.67.0' in source
