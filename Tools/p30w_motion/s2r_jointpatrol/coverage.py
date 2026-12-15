"""One provenance-checked example per distinct map. Do not rank or select on outcome."""
from collections import defaultdict
from pathlib import Path
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import hashlib,sqlite3,csv,sys,io
from .context import HERE

def representative(rows):
    if not rows or len(set(r[0] for r in rows))!=len(rows):
        raise ValueError('missing or ambiguous path')
    return min(rows,key=lambda r:r[0])

def confirm(args):
    root,world,samples=args
    source,table,digest,reason=representative(samples)
    p=root/source
    if p.resolve()!=p or not p.is_relative_to(root) or p.name!='trace.npz':
        raise ValueError('noncanonical source '+source)
    with p.open('rb') as file:
        if hashlib.file_digest(file,'sha256').hexdigest()!=digest:raise ValueError(source)
    return [*world,table,reason,source,digest]

def csv_text(root):
    groups={'arrival_runs':'FKP','visibility_runs':'M','reserve_runs':'N','refuge_runs':'R',
            'sweep_runs':'S','coasting_runs':'TU','earlystop_patrol':'V','jointpatrol_patrol':'W'}
    pool=defaultdict(list)
    path=HERE/'巡检.sqlite3'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        worlds=db.execute('SELECT site,label,family,grid_cm,shape_sha256 FROM jointpatrol_worlds ORDER BY site').fetchall()
        if len(worlds)!=396 or len({v[2] for v in worlds})!=107 or any(len({v[i] for v in worlds})!=396 for i in (0,3,4)):
            raise ValueError('duplicate world')
        for table,ids in groups.items():
            col='source' if table=='arrival_runs' else 'path'
            query=f'SELECT DISTINCT r.site,f.path,f.sha256,r.reason FROM {table} r JOIN files f ON f.sha256=r.trace AND f.path=r.{col}'
            for s,p,h,r in db.execute(query):
                if s[0] in ids:pool[s].append((p,table,h,r))
    if {w[0] for w in worlds}!=set(pool):raise ValueError('missing maps')
    out=io.StringIO()
    writer=csv.writer(out)
    writer.writerow(['地图','工位','类别','厘米栅格SHA256','归一形状SHA256','证据视图','示例结束原因','原始轨迹相对路径','轨迹SHA256'])
    with ThreadPoolExecutor(6) as exe:writer.writerows(exe.map(confirm,[(root,w,pool[w[0]]) for w in worlds]))
    return out.getvalue().encode('utf-8-sig')

if __name__=='__main__':
    payload=csv_text(Path(sys.argv[1]))
    dest=HERE/'环境索引.csv'
    if not dest.exists():
        with dest.open('xb') as fd:fd.write(payload)
    if payload!=dest.read_bytes():raise ValueError('catalog drift')
    print('MATCH 396 worlds, 107 families, 396 trace hashes',hashlib.sha256(payload).hexdigest())
