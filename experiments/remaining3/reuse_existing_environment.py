"""Link installed environment and immutable assets; install/upgrade nothing."""
from pathlib import Path
import argparse,json,hashlib,os,subprocess
HERE=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('--from',dest='previous',type=Path,required=True);p.add_argument('--python',type=Path);a=p.parse_args();previous=a.previous.expanduser().resolve()
assert previous!=HERE,'Choose the previous installed Swiss program directory'
manifest=json.loads((HERE/'input_manifest.json').read_text(encoding='utf-8'))['files']
for rel,h in manifest.items():
    if rel.startswith(('models/','vendor/')):assert (previous/rel).is_file() and sha(previous/rel)==h,'Previous shared asset differs: '+rel
for name in ['models','vendor']+([] if a.python else ['.venv']):
    source=previous/name;target=HERE/name;assert source.is_dir(),'Missing installed directory: '+str(source)
    if target.exists() or target.is_symlink():assert target.resolve()==source.resolve(),'Existing target differs; no overwrite: '+str(target)
    else:target.symlink_to(source,target_is_directory=True)
python=a.python.expanduser().resolve() if a.python else HERE/'.venv/bin/python'
assert python.is_file(),'Installed Python not found. Supply --python /actual/environment/bin/python'
subprocess.run([str(python),'-c','import sys; assert sys.version_info[:2]==(3,11), "Python3.11 required"'],check=True)
print('Reused existing environment/model/vendor. No installation performed.')
if a.python:print('Before starting: export PM10_PYTHON="'+str(python)+'"')
print('Next: bash start.sh --check')
