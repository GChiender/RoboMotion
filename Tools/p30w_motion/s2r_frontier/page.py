"""Build the offline geometry holdout explorer from official audit rows and raw tracks."""
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

MAP = '8382354688a7d4e5866eeb8a3f980e2438fd19993c7a0571ad9c45d2a36ade28'
PLAN = 'c04aadf95ba8e7b79da82d5190208e08714cd51a9cf76aa933b737c3eb91475d'
MODELS = {'sr9':['base','straight','raw100','sync100'],'fit1':['base','straight']}
SITES = [f'F{j:02}' for j in range(1,33)]


def require(ok, name):
    if not ok:
        raise ValueError(name)


def validate(plan, rows):
    jobs = [(s,d,k) for s in SITES for d,methods in MODELS.items() for k in methods]
    require(plan['offline'] is True and plan['part']=='新图'
            and list(map(tuple,plan['jobs']))==jobs,'scheduled geometry holdout')
    require([(r['site'],r['model'],r['method']) for r in rows]==jobs,'incomplete audit')
    return rows


def read(root, relative, digest=None):
    path = root/relative
    require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),'outside archive')
    data = path.read_bytes()
    require(not digest or sha256(data).hexdigest()==digest,'digest '+str(relative))
    return json.loads(data)


def lower(scene, line):
    """Same 20 ms chord lower bound as s2r_initial.sites_check.lower, plus its index."""
    x,y = line.T
    w,h = scene['size']
    d = np.minimum.reduce([x,y,w-x,h-y])
    for l,b,r,t,_ in scene['boxes']:
        d = np.minimum(d,np.hypot(np.maximum(np.maximum(l-x,0),x-r),
                                  np.maximum(np.maximum(b-y,0),y-t)))
    bounds = (d[:-1]+d[1:]-np.linalg.norm(np.diff(line,axis=0),axis=1))*.5
    i = int(bounds.argmin())
    return float(bounds[i]), i+1


def inspect(root,s,r,tracks):
    site,d,k = r['site'],r['model'],r['method']
    a = 'base' if k=='base' else 'late'
    folder = f'新图/{k}/{a}/45/normal/normal/bounded/DW/ramp/{site}_{d}_hybrid_normal'
    trace = r['trace']
    require((r['part'],r['arm'],r['batch'],r['scenario'],r['layout'])==('新图',a,k,'normal',s['label']),'scope')
    require(int(r['lag_ms'])==(100 if k.endswith('100') else 0) and
            int(r['aligned'])==int(k in ('straight','sync100')),'lag')
    meta = read(root,folder+'/result.json')
    steps,tasks,ms = (int(r[x]) for x in ('steps','tasks','end_ms'))
    require((meta['site'],meta['model'],meta['mode'],meta['n'],meta['ms'],meta['end'],meta['acks'],
             meta['map_sha'],meta['npz'])==(site,d,'hybrid',tasks,ms,r['reason'],steps,s['hash'],trace),'receipt')
    require(r['path']==folder+f'/{site}_{d}_flat_clean/trace.npz','trace path')
    path = root/r['path']
    require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve()) and
            sha256(path.read_bytes()).hexdigest()==trace,'trajectory digest')
    with np.load(path,allow_pickle=False) as z:
        plant=z['plant']
        line=np.vstack((z['warm'][-1:,:2],plant[:,:2]))
        still=not z['command'][-1].any()
    require(len(plant)*20==ms and np.isfinite(line).all() and
            sha256(plant.tobytes()).hexdigest()==r['plant'],'trajectory state')
    home=float(np.linalg.norm(line[-1]-s['start'])*1000)
    gap,at=lower(s,line)
    require(abs(home-float(r['home_mm']))<1.e-6 and abs(gap-float(r['clearance_m']))<1.e-8,'geometry')
    signed=int(r['signed'])
    require(0<=signed<=int(r['photos'])<=3 and 0<=steps<=tasks,'counts')
    ok=bool(int(r['strict']))
    require(ok==bool(int(r['completed']) and gap>=.67 and int(r['blocked']) and still
                     and home<=80 and int(r['stable']) and signed==3),'strict')
    if ok:
        require(steps==tasks and r['reason']=='complete','successful receipt')
    if trace not in tracks:
        index = np.unique(np.r_[0:len(line):25,at,len(line)-1])
        tracks[trace] = dict(xy=line[index].round(4).tolist(),ms=(index*20).tolist(),
                             nearest=int(np.searchsorted(index,at)))
    return dict(ok=ok,reason=r['reason'],steps=steps,tasks=tasks,signed=signed,ms=ms,
                home=round(home,4),gap=round(gap,7),trace=trace,engaged=int(r['engaged']))


def payload(root):
    plan=read(root,'新图/冻结.json',PLAN)
    layouts=read(root,'新图/地图.json',MAP)
    fp=root/'新图核验/任务.csv'
    require(not fp.is_symlink() and fp.resolve().is_relative_to(root.resolve()),'audit path')
    with fp.open(encoding='utf-8-sig',newline='') as f:
        rows=validate(plan,list(csv.DictReader(f)))
    tracks={}
    cases={k:dict(**s,runs={name:{} for name in MODELS}) for k,s in layouts.items()}
    for r in rows:
        scene=cases[r['site']]
        scene['runs'][r['model']][r['method']]=inspect(root,scene,r,tracks)
    return dict(models=MODELS,sites=list(cases.values()),tracks=tracks)


def write(run: Path,out: Path):
    require(not out.exists() and not out.is_symlink(),'output exists')
    data=json.dumps(payload(run),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    template=Path(__file__).with_suffix('.html').read_text()
    require(template.count('__DATA__')==1,'template')
    with out.open('x',encoding='utf-8') as dest:
        dest.write(template.replace('__DATA__',data))


if __name__=='__main__':
    write(*map(Path,sys.argv[1:]))
