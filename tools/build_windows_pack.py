"""Build a working-tree Windows distribution from explicit code/asset allowlists."""
import argparse
from pathlib import Path
import hashlib,json,platform,shutil,subprocess,zipfile
from datetime import datetime,timedelta,timezone

APP='pasta_weight_app_v2'
DENIED_PARTS={'data','user_data','__pycache__','.venv','.git','.pytest_cache','models','backups','tests','research_tests'}
WINDOWS_FILES = ('setup_windows.bat', 'start_windows.bat', 'start_lan.bat', 'verify_install.py',
                 'launch_windows.py', 'smoke_test.py', 'README_JA.md', 'SMARTPHONE_JA.md', 'VALIDATION_JA.md')

def inputs(root):
    # ローカルに置いた作業用スクリプトやテスト用のデータを配布しない。
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--', APP], cwd=root)
    files = []
    for name in tracked.decode('utf-8').split('\0'):
        rel = Path(name)
        if (rel.suffix == '.py' and not DENIED_PARTS.intersection(rel.parts)
                and (len(rel.parts) == 2 or rel.parts[1] in {'pasta_ml', 'experiments'})):
            files.append(rel)
    files += [Path(APP)/n for n in ('requirements.txt','requirements-dev.txt','requirements-research.txt','requirements-local-vision.txt','sheetless_area_v2.json','ui/design.css','components/browser_control/index.html','components/mask_brush/index.html','sample_images/demo_spread_12.png','sample_images/demo_bundle_16.png')]
    files += [Path('.streamlit/config.toml'), Path('README_FIRST.md'), Path('README_まず最初に.txt')]
    files += [Path('tools/check_safari_layout.py'), Path('tools/diagnose_photo_manifest.py'), Path('tools/foundation_mask_editor.html')]
    files += [Path('docs/assets/capture_sheet')/n for n in ('Pasta_Lens_A4_reference_v1.pdf','Pasta_Lens_A4_reference_v1.svg','geometry.json','README_JA.md')]
    files += [Path('docs') / name for name in (
        '10_UI_FLOW.md', 'Pasta_Lens_Guide.pdf',
        '30_DIRECT_WEIGHT_STABILITY.md', '31_INDEPENDENT_CAPTURE_PROTOCOL.md',
        '32_CAPTURE_COLLECTION_PLAN.md', '35_UI_POLISH_REPORT.md',
        '36_MANUAL_WEIGHT_RECOVERY.md', '37_INTEGRATION_RELEASE.md',
        '38_DENSE_WEIGHT_DIAGNOSIS.md', '39_WEIGHT_DISPLAY_FIX.md',
        '41_SINGLE_PHOTO_NEXT.md', '42_OPERATION_LOGS.md',
        '43_LOCAL_VISION.md', '44_SHEETLESS_WEIGHT.md', '45_FINAL_RELEASE.md',
    )]
    return sorted(set(files))


def build(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Use a new output directory; previous packages are never overwritten')
    output.mkdir(parents=True)
    for rel in inputs(root):
        src=root/rel
        if not src.is_file() or src.is_symlink():raise ValueError('Missing/unsafe input: '+str(rel))
        target=output/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
    for name in WINDOWS_FILES:
        src=root/'packaging/windows'/name
        if src.is_symlink():raise ValueError('Unsafe packaging input: '+str(src))
        target=output/src.name
        if src.suffix=='.bat':target.write_bytes(src.read_text(encoding='ascii').replace('\r\n','\n').replace('\n','\r\n').encode('utf-8'))
        else:shutil.copy2(src,target)
    # pip resolves includes relative to the requirements file, not the shell cwd.
    requirements=(root/'packaging/windows/requirements.txt').read_text(encoding='utf-8').replace('-r ../../pasta_weight_app_v2/requirements.txt', '-r pasta_weight_app_v2/requirements.txt')
    (output/'requirements.txt').write_text(requirements, encoding='utf-8')
    shutil.copy2(root/'packaging/windows/.gitignore',output/'.gitignore')
    info = dict(
        date=datetime.now(timezone(timedelta(hours=9))).date().isoformat(),
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=root).decode('utf-8').strip(),
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root).decode('ascii').strip(),
        source=('working_tree_including_uncommitted_changes'
                if subprocess.check_output(['git','status','--porcelain'],cwd=root).strip() else 'committed_tree'),
        personal_data_included=False, models_included=True, model_files=[APP + '/sheetless_area_v2.json'])
    (output / 'RELEASE_INFO.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    from importlib.metadata import version
    runtime = f'{platform.system()}/Python {platform.python_version()} build environment; not a Windows lock file'
    libraries = ('streamlit','opencv-python-headless','numpy','Pillow','pandas')
    (output / 'TESTED_VERSIONS.txt').write_text(
        runtime + '\n' + ''.join(f'{n}=={version(n)}\n' for n in libraries), encoding='utf-8')
    paths = sorted(p for p in output.rglob('*') if p.is_file())
    (output / 'FILES.txt').write_text(
        ''.join(p.relative_to(output).as_posix() + '\n' for p in paths) + 'FILES.txt\nMANIFEST_SHA256.txt\n',
        encoding='utf-8')
    paths.append(output / 'FILES.txt')
    (output / 'MANIFEST_SHA256.txt').write_text(
        ''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.relative_to(output).as_posix() + '\n'
                for p in sorted(paths)), encoding='utf-8')
    archive=output.with_suffix('.zip')
    if archive.exists():raise ValueError('Archive already exists')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,output.name+'/'+p.relative_to(output).as_posix())
    return archive


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    print(build(Path(__file__).resolve().parents[1],args.output))
