"""Build a self-contained view; retain the source timing and pair identity for each measurement."""
import json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from .collate import load,read,require,sha


def bundle(root):
    maps=load(root/'地图.json')
    meta=load(root/'摘要.json')
    require(meta['identical']==120 and meta['normal']['checks']==240,'paired trajectories required')
    rows=read(root/'normal-a/任务.csv')
    fine={(r['site'],r['model'],int(r['index'])):r for r in read(root/'fine/全部.csv')}
    stats=defaultdict(list)
    for r in read(root/'normal-a/回执.csv'):
        if r['mode']=='hybrid':
            stats[(r['site'],r['model'])].append(r)
    for r in rows:
        site,model=r['site'],r['model']
        if r['mode']!='hybrid':continue
        scene=maps[site]
        base=root/'full'/r['source']
        case=load(base/'case.json')
        trace=base/case['name']
        require(sha(trace/'trace.npz')==r['trace'] and sha(trace/'review.json')==r['decision'],'trajectory changed')
        log=load(trace/'review.json')
        ack=stats[site,model]
        with np.load(trace/'trace.npz') as z:
            path=np.vstack([z['warm'][-1,:2],z['plant'][:,:2]])
        def xy(i):return [round(float(v),4) for v in path[i]]
        steps=[];begin=0
        for i,(rec,task) in enumerate(zip(ack,log['tasks'],strict=True)):
            check=fine[site,model,i]
            require(int(rec['index'])==i and rec['ms']==check['ms'] and r['trace']==check['trace'],'step')
            at=int(rec['ms'])//20
            pts=[xy(begin)]
            for j in range(begin+10,at,10):
                if sum((path[j]-pts[-1])**2)>.04**2:pts.append(xy(j))
            pts.append(xy(at))
            steps.append(dict(name='取证 '+str(task[0]+1) if task[3] else '返航' if i==len(ack)-1 else '移动',
                p=pts,goal=task[1],t=at/50,mm=float(check['max_m'])*1000,deg=float(check['max_deg']),
                v=float(check['max_v'])*1000,g=float(check['max_g']),xyz=float(rec['spin_xyz']),
                range_age=int(rec['range_age']),ok=int(check['all_ok'])))
            begin=at
        pause,restart,since=log['restarts'][0]
        scene[model]=dict(steps=steps,m=float(r['distance']),duration=int(r['ms'])/1000,
                 clearance=float(r['min_clearance']),trigger=pause,release=restart,clear=restart-since,
                 held=xy(restart//20),digest=r['trace'][:12])
    require(sum(len(m[k]['steps']) for m in maps.values() for k in ('sr9','fit1'))==2696,'actions')
    return maps


def write(root,out):
    data=json.dumps(bundle(root),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    code=Path(__file__).with_suffix('.html').read_text()
    with out.open('x') as f:f.write(code.replace('/*DATA*/',data))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
