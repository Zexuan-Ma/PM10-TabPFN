"""Export a single tuning folder's compressed CV detail for review."""
from pathlib import Path
import argparse,sqlite3,gzip,json,csv
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();out=a.out or a.folder/'exported_cv';out.mkdir(parents=True,exist_ok=True)
db=sqlite3.connect('file:'+str((a.folder/'candidate_folds.sqlite').resolve()).replace('\\','/')+'?mode=ro',uri=True)
for candidate,fold,blob in db.execute('SELECT candidate,fold,payload FROM fold_records ORDER BY candidate,fold'):
    d=json.loads(gzip.decompress(blob));(out/f'candidate{candidate:02}_fold{fold}.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
db.close();print(str(out))
