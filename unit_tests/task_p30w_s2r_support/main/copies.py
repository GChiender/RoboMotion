"""Check repeated output bytes against the hash inventory of the local sealed payload."""
from pathlib import Path
from contextlib import closing
from hashlib import file_digest
from collections import Counter
import csv,json,sqlite3,sys
def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def count(a):
    path=a/'备份目录.sqlite3'
    if digest(path)!=json.loads((a/'备份目录.json').read_text())['sha256']:raise ValueError('inventory changed')
    with closing(sqlite3.connect(path.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        backed=set(db.execute("SELECT sha256,bytes FROM objects WHERE kind='payload'"))
    counters=Counter()
    known=set()
    examples=[]
    rows=[]
    for f in sorted((a/'巡检/试验').rglob('*')):
        if f.is_symlink():raise ValueError('alias')
        if not f.is_file():continue
        key=(digest(f),f.stat().st_size)
        label='same_content' if key in backed else 'unlisted'
        counters[label]+=1
        counters[label+'_bytes']+=key[1]
        if key in backed:known.add(key)
        elif len(examples)<5:examples.append(f.name)
        rows.append((f.relative_to(a),*key,label))
    result=dict(counters,unique_existing=len(known),examples=examples)
    if '--write' in sys.argv:
        with (a/'复跑字节.csv').open('x',encoding='utf-8-sig',newline='') as out:
            w=csv.writer(out)
            w.writerow(['path','sha256','bytes','coverage'])
            w.writerows(rows)
    else:
        with (a/'复跑字节.csv').open(encoding='utf-8-sig') as src:
            stored=list(csv.reader(src))
        if stored[1:]!=[list(map(str,r)) for r in rows]:raise ValueError('inventory mismatch')
    return result
if __name__=='__main__':print(json.dumps(count(Path(__file__).resolve().parent),indent=2))
