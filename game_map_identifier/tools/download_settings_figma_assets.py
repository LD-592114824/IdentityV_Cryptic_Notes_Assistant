"""Download exact static assets from the saved Figma design context."""
import concurrent.futures
import json
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / 'src/presentation/qt/assets/settings'
target.mkdir(parents=True, exist_ok=True)
manifest = {}
jobs = {}
for source in sorted((root / 'reports').glob('figma_context_*.txt')):
    context = source.read_text(encoding='utf-8')
    variables = dict(re.findall(r'const (\w+) = "(https://www.figma.com/api/mcp/asset/[^\"]+)"', context))
    page = source.stem.removeprefix('figma_context_')
    slots = {}
    for name, variable in re.findall(r'data-name="([^\"]+)">\s*<img[^>]+src=\{(\w+)\}', context):
        if variable not in variables:
            continue
        url = variables[variable]
        filename = url.rsplit('/', 1)[1]
        jobs[filename] = url
        slots[name] = filename
    manifest[page] = slots

def fetch(job):
    filename, url = job
    path = target / filename
    if not path.exists() or path.stat().st_size == 0:
        subprocess.run(['curl.exe', '-f', '-sS', '-L', '--retry', '2', url, '-o', str(path)], check=True)
    if path.stat().st_size == 0:
        raise RuntimeError(filename)
    return filename

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(fetch, jobs.items()))
(target / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'Downloaded {len(jobs)} assets; {sum(map(len, manifest.values()))} design slots')
