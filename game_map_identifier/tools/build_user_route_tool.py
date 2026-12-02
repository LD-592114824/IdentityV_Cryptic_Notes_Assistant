"""Create a standalone script directory with a read-only template snapshot."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.route_reconstruction import MODES, template_catalog


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    args=parser.parse_args();out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    (out/'src').mkdir();(out/'tools').mkdir()
    (out/'src/__init__.py').write_text('',encoding='utf-8')
    files=['src/route_reconstruction.py','src/route_pairing.py','tools/user_route_import.py','tools/route_point_picker.py']
    for name in files:shutil.copy2(ROOT/name,out/name)
    records=[]
    for mode in MODES:
        for (number,floor),path in template_catalog(ROOT,mode).items():
            relative=Path('templates')/mode/number/(floor+'.png')
            target=out/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
            records.append(dict(mode=mode,map_id=number,floor=floor,file=relative.as_posix(),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (out/'templates/catalog.json').write_text(json.dumps(dict(schema_version=1,templates=records),
        ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'requirements.txt').write_text('numpy>=1.24\nopencv-python>=4.8\nPillow>=10\n',encoding='utf-8')
    shutil.copy2(ROOT/'docs/user_route_import.md',out/'使用说明.md')
    # Existing development interpreter makes this host immediately usable;
    # other machines use a local .venv or installed Python. No hidden pip run.
    launcher='''$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'tools/user_route_import.py'
$candidates = @((Join-Path $PSScriptRoot '.venv/Scripts/python.exe'), 'D:/IVH/.venv/Scripts/python.exe')
foreach ($candidate in $candidates) {
    if (Test-Path -LiteralPath $candidate) { & $candidate -X utf8 $script --gui; exit $LASTEXITCODE }
}
if (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -X utf8 $script --gui; exit $LASTEXITCODE }
if (Get-Command python -ErrorAction SilentlyContinue) { & python -X utf8 $script --gui; exit $LASTEXITCODE }
Write-Host 'Python was not found. See the installation steps in the README.'
exit 1
'''
    (out/'launch.ps1').write_text(launcher,encoding='utf-8-sig')
    (out/'启动路线重建.cmd').write_text('@echo off\r\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1"\r\nif errorlevel 1 pause\r\n',encoding='ascii')
    manifest={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in out.rglob('*') if p.is_file()}
    (out/'bundle_sha256.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(out),template_count=len(records),files=len(manifest)),ensure_ascii=False))


if __name__=='__main__':main()
