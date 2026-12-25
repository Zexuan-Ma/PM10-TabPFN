import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'package_manifest.json').read_text(encoding='utf-8'))
bad=[]
for rel,h in manifest['files'].items():
    p=root/rel
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:bad.append(rel)
print(json.dumps({'passed':not bad,'files_checked':len(manifest['files']),'errors':bad},indent=2))
raise SystemExit(bool(bad))
