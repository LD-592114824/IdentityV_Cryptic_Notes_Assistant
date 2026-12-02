"""Build a version-specific Inno upgrade from two full release inventories."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def inventory(release):
    app = (release / 'application').resolve()
    script = (release / 'installer.iss').read_text(encoding='utf-8-sig')
    lines = script.split('[Files]\n', 1)[1].split('\n[', 1)[0]
    entries = {}
    for line in lines.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r'Source: "([^"]+)"; DestDir: "\{app\}([^"]*)"; DestName: "([^"]+)"; Flags: ignoreversion', line)
        if not match:
            raise ValueError(f'Unknown full installer entry: {line}')
        source, folder, name = match.groups()
        relative = Path(folder.lstrip('\\')) / name
        if relative.is_absolute() or '..' in relative.parts or relative in entries:
            raise ValueError(f'Invalid destination: {relative}')
        source = Path(source).resolve()
        if not source.is_relative_to(app):
            raise ValueError(f'Unexpected package source: {source}')
        with source.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        entries[relative] = (digest, line)
    return entries


def build(previous, current, compiler):
    old, new = inventory(previous), inventory(current)
    old_meta, new_meta = [json.loads((r / 'application/release.json').read_bytes()) for r in (previous, current)]
    start, end = old_meta['version'], new_meta['version']
    if old_meta['product_id'] != new_meta['product_id'] or tuple(map(int, start.split('.'))) >= tuple(map(int, end.split('.'))):
        raise ValueError('Expected a newer release of the same product')
    unchanged = {p for p in new.keys() & old.keys() if old[p][0] == new[p][0]}
    changed = new.keys() - unchanged
    removed = old.keys() - new.keys()
    # These files identify the base even when both will be replaced.
    required = unchanged | {Path('release.json'), Path('GameMapIdentifier.exe')}
    manifest = current / 'patch-base.txt'
    manifest.write_text('\n'.join(f'{old[p][0]} {p}' for p in sorted(required)), encoding='utf-8-sig')
    setup = (current / 'installer.iss').read_text(encoding='utf-8-sig').split('[Tasks]', 1)[0]
    name = f'IdentityVTreasureAssistant-{start}-to-{end}-Patch'
    setup = re.sub(r'(?m)^OutputBaseFilename=.*$', f'OutputBaseFilename={name}', setup)
    setup = setup.replace('[Languages]', f'AppVerName=第五人格摸金助手 {start} → {end} 升级补丁\nDisableDirPage=no\nUninstallable=RegisteredInstallation\n[Languages]')
    files = [f'Source: "{manifest}"; Flags: dontcopy']
    # Publish the installed version marker after the payload.
    files += [new[p][1] for p in sorted(changed, key=lambda p: (p == Path('release.json'), p))]
    delete = '\n'.join(f'Type: files; Name: "{{app}}\\{p}"' for p in sorted(removed))
    code = r'''
[Code]
function RegisteredInstallation: Boolean;
var Existing: String;
begin
  Result := RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{93BD9E30-4563-4A3E-A3CD-40C763698F51}_is1', 'InstallLocation', Existing);
  if Result then Result := CompareText(RemoveBackslashUnlessRoot(Existing), RemoveBackslashUnlessRoot(WizardDirValue)) = 0;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var Lines: TArrayOfString; I: Integer; RelPath, FilePath, Expected: String;
begin
  Result := '当前目录不符合本补丁的版本或完整性要求。请选择原安装目录，或从 feixialedi.com 下载完整安装包。';
  ExtractTemporaryFile('patch-base.txt');
  if not LoadStringsFromFile(ExpandConstant('{tmp}\patch-base.txt'), Lines) then exit;
  for I := 0 to GetArrayLength(Lines) - 1 do begin
    Expected := Copy(Lines[I], 1, 64);
    RelPath := Copy(Lines[I], 66, MaxInt);
    FilePath := AddBackslash(WizardDirValue) + RelPath;
    if not FileExists(FilePath) then begin Log('Missing patch prerequisite: ' + RelPath); exit; end;
    if CompareText(GetSHA256OfFile(FilePath), Expected) <> 0 then begin Log('Modified patch prerequisite: ' + RelPath); exit; end;
  end;
  Result := '';
end;
'''
    script = current / 'patch.iss'
    script.write_text(setup + '\n[Files]\n' + '\n'.join(files) + '\n[InstallDelete]\n' + delete + '\n' + code, encoding='utf-8-sig')
    with (current / 'patch-compile.log').open('w', encoding='utf-8') as log:
        subprocess.run([str(compiler), str(script)], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'{name}: {len(changed)} changed/new, {len(unchanged)} reused, {len(removed)} obsolete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('previous', 'current', 'compiler'):
        parser.add_argument('--' + key, required=True, type=Path)
    build(**vars(parser.parse_args()))
