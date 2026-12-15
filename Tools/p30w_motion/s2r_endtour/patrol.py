"""Re-run a named simulated mission or a deterministic panel of distinct families."""
import argparse,json,csv
from collections import Counter
from pathlib import Path
from . import atlas_run as run
from .atlas_sources import save,write
from .atlas import CASES
from .source import HERE,sha
from .score import load
from s2r_continuum.core import read
ROOT=HERE.parent/'atlas/正式'
PIN='e1702ddf38d1e60d58a88d78b7ca945112c0bf50bb686307c4b2270adb2728a0'
def require(value,name):
    if not value:raise ValueError(name)
def layouts():
    pin=ROOT.parent/'SHA256SUMS'
    require(sha(pin)==PIN,'atlas seal')
    hashes={str(Path(k).name):h for h,k in [line.split('  ',1) for line in pin.read_text().splitlines()] if '/正式/' in k}
    require(all(sha(ROOT/k)==h for k,h in hashes.items()) and len(hashes)==19,'layout changed')
    info=run.lock(ROOT)
    proof=load(ROOT/'工单冻结.json')
    require(info=={k:proof[k] for k in info},'dispatcher changed')
    data=read(ROOT/'场景.csv')
    require(len(data)==len(set(v['site'] for v in data))==532 and len({v['family'] for v in data})==123,'wrong atlas')
    return data
def choose(worlds,site,n):
    if site is not None:
        selected=[x for x in worlds if x['site']==site]
        require(n is None and len(selected)==1,'specify an existing site or a family count')
        return selected
    require(type(n) is int and 1<=n<=123,'expected 1 to 123 families')
    distinct={}
    for r in sorted(worlds,key=lambda v:v['shape']):distinct.setdefault(r['family'],r)
    return list(distinct.values())[:n]

def replay(site,n,mode,dest):
    if dest is not None:
        require(dest.is_absolute() and dest.resolve()==dest and not dest.exists() and not dest.is_symlink()
            and dest.parent.is_dir(),'fresh local path')
    cases=CASES if mode=='all' else [mode]
    require(all(k in CASES for k in cases),'unknown mode')
    selected=choose(layouts(),site,n)
    shapes=load(ROOT/'几何.json');plans=load(ROOT/'预案.json')
    source=[read(ROOT/(k+'.csv')) for k in run.TABLES]
    tables=[[] for _ in run.TABLES]
    roster={(v['site'],k) for v in selected for k in cases}
    for record in selected:
        label=record['site']
        for k in cases:
            job,events,lines,visits=run.issue(label,k,shapes[label],plans[label])
            for table,rows in zip(tables,([job],events,lines,visits),strict=True):table.extend(rows)
    for name,left,right in zip(run.TABLES,tables,source,strict=True):
        normalize=lambda row:tuple('' if v is None else str(v) for v in row.values())
        arrange=lambda rows:sorted([normalize(x) for x in rows],key=lambda r:(r[0],r[1]))
        require(arrange(left)==arrange([r for r in right if (r['site'],r['mode']) in roster]),'unverified '+name)
    counter=Counter(r['outcome'] for r in tables[0])
    result=dict(device=False,online=False,scope='geometry',family_count=len(selected),modes=list(cases),missions=len(tables[0]),
        complete=counter['complete'],partial_return=counter['returned'],stopped=counter['stopped'],refused=counter['refused'],
        stations=len(tables[-1]),events=len(tables[1]),reproduced=True,source=PIN,sites=[x['site'] for x in selected])
    if dest is not None:
        dest.mkdir(mode=0o700)
        save(dest,'布局',selected)
        for name,rows in zip(run.TABLES,tables,strict=True):
            if rows:save(dest,name,rows)
        write(dest/'结果.json',result)
    if site:result['details']=tables[0]
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('site',nargs='?')
    opt.add_argument('--families',type=int)
    p.add_argument('--mode',choices=[*CASES,'all'],default='normal')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    print(json.dumps(replay(a.site or ('F01' if a.families is None else None),a.families,a.mode,a.out),ensure_ascii=False,indent=2))
