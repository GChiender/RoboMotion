"""Refine the front calf solver transition in simulation."""
import sys,itertools,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from . import calf,stand as s,touch

GRID=list(itertools.product((.001,.002,.004),[i/100 for i in range(80,91)]))


def change(bot,p):
    if p==calf.BASE:return touch.leg_only(bot,calf.THIGH)
    s.require(p in GRID,'range')
    out=touch.leg_only(bot,calf.THIGH)
    m=out.model
    for n in calf.NAMES:
        j=m.joint(n).dofadr[0]
        s.require(m.dof_frictionloss[j]==4.5 and m.dof_solref[j,0]==.002,'wrong model')
        m.dof_solref[j,0]=p[0]
        m.dof_solimp[j,:2]=p[1]
    return out


def pairs(r):
    return {e['joint']:e['pair'] for e in r['edges']['release']}


def rank(rows,ref):
    s.require(len(rows)==len(ref),'count')
    scores=[]
    for a,b in zip(rows,ref):
        for k,y in b['scores'].items():
            x=a['scores'][k]
            if x['passed_axes']<y['passed_axes'] or (y['passed'] and not x['passed']):return None
        q=pairs(a)
        for j,p in pairs(b).items():
            if 'hip' in j and p and (not q[j] or (p['interval_within_4ms'] and not q[j]['interval_within_4ms'])):
                return None
        scores.extend(q[k] for k in calf.NAMES)
    return (scores.count(None),sum(1 for p in scores if p and not p['interval_within_4ms']),
        max((abs(p['real_minus_sim_ms']) for p in scores if p),default=0),
        sum(sum(r['early_mse']) for r in rows)/(2*len(rows)))


def one(args):
    with patch.object(calf,'change',change):
        return calf.one(args)


def run(base,out):
    out.mkdir()
    s.write(out/'plan.json',dict(code=s.sha(Path(__file__)),grid=GRID,train=calf.TRAIN,check=calf.TEST,
        columns=['friction_solref_s','friction_solimp'],original=calf.BASE,
        original_columns=['frictionloss_nm','friction_solimp']))
    with ProcessPoolExecutor(max_workers=9) as pool:
        raw=list(pool.map(one,[(base,n,p,None) for p in [calf.BASE]+GRID for n in calf.TRAIN]))
        ref=raw[:2]
        scores=[rank(raw[i:i+2],ref) for i in range(0,len(raw),2)]
        best=min(((score,p) for p,score in zip([calf.BASE]+GRID,scores) if score is not None))[1]
        s.write(out/'frozen.json',dict(first=raw,ranking=scores,best=best))
        rows=list(pool.map(one,[(base,n,p,out) for n in calf.TRAIN+calf.TEST for p in dict.fromkeys((calf.BASE,best))]))
    s.tables(out,rows)
    print('best',best,'admitted',len([x for x in scores if x]))
    for row in rows:
        if row['segment'] in calf.TRAIN:s.require(row in raw,'changed')
        y=row['scores']
        q=pairs(row)
        print(row['segment'],row['model'],[(r['passed_axes'],r['passed']) for r in y.values()],
              [round(q[n]['real_minus_sim_ms'],2) if q[n] else None for n in calf.NAMES],
              sum(p['interval_within_4ms'] for p in q.values() if p),sum(bool(p) for p in q.values()))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
