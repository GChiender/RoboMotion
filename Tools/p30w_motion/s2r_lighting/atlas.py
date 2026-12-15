"""Browse the verified historical samples and separate today's matched simulations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from collections import defaultdict
import csv,json,re,sqlite3,sys
import numpy as np
from s2r_jointpatrol import coverage
from s2r_frontier.bundle import require,sha
from .context import HERE

def positions(plant):
    if (plant.ndim!=2 or not len(plant) or plant.shape[1]<2
            or not np.isfinite(plant[:,:2]).all()):
        raise ValueError('trajectory')
    take=np.linspace(0,len(plant)-1,min(len(plant),501),dtype=int)
    return plant[take,:2].astype(float).round(4).tolist()

def proposals(site,values):
    if not site.startswith('W') and not values:return []
    groups=['空场','单穿','后向']
    if (not re.fullmatch(r'W1(?:0[1-9]|[12][0-9]|3[0-2])',site) or
            sorted(v[1] for v in values)!=sorted(groups) or any(r[0]!=site for r in values)):
        raise ValueError('inconsistent review records')
    out=[]
    for name in groups:
        _,_,reason,done,yes=next(r for r in values if r[1]==name)
        if done not in (0,1) or yes not in (0,1) or yes>done:raise ValueError('outcome')
        out.append(dict(scenario=name,reason=reason,qualified=bool(yes),complete=bool(done),
            command=f'bash Tools/p30w_motion/s2r_lighting/rerun.sh run 改线{name} {site}'))
    return out

def encode(data):
    return json.dumps(data,allow_nan=False,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')

def gather(root):
    idx=coverage.HERE/'环境索引.csv'
    require(idx.read_bytes()==coverage.csv_text(root),'changed historical evidence')
    with idx.open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))[1:]
    jobs=defaultdict(list)
    with closing(sqlite3.connect((HERE/'巡检.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        for r in db.execute("select site,cohort,reason,complete,qualified from lighting_patrol where variant='改线'"):
            jobs[r[0]].append(r)
        maps=db.execute('select site,label,family,grid_cm,shape_sha256 from jointpatrol_worlds order by site').fetchall()
    require([tuple(r[:5]) for r in rows]==maps and len(jobs)==32,'catalog')
    def item(row):
        k,label,family,grid,shape,origin,reason,source,digest=row
        p=root/source
        with p.open('rb') as f:
            with np.load(f,allow_pickle=False) as z:
                xy=positions(z['plant'])
        require(sha(p)==digest,'different trace')
        return dict(id=k,label=label,family=family,reason=reason,source=source,sha=digest,points=xy,
                    runs=proposals(k,jobs.get(k,[])))
    with ThreadPoolExecutor(6) as pool:
        data=list(pool.map(item,rows))
    require(sum(bool(r['runs']) and all(x['qualified'] for x in r['runs']) for r in data)==27,'wrong gate')
    return data

def render(rows):
    tpl=Path(__file__).with_suffix('.html').read_text()
    require(tpl.count('__DATA__')==1,'template')
    return tpl.replace('__DATA__',encode(rows))

if __name__=='__main__':
    data=gather(Path(sys.argv[1]))
    result=HERE/'巡检环境.html'
    if len(sys.argv)>2:
        require(result.read_text()==render(data),'atlas')
    else:
        with result.open('x') as out:out.write(render(data))
    print('MATCH atlas',len(data),len(set(x['family'] for x in data)),sha(result))
