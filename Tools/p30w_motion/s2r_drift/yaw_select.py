"""Score six full P84 routes, freeze one intervention, then run the rest without retuning."""
from pathlib import Path
import sys
import numpy as np
from . import yaw as y
from .yaw import load,require,sha,score,run,sim,ROOT


def choose(rows):
    ranking=[]
    for i,mode in enumerate(y.MODES):
        group=[r for r in rows if r['mode']==mode]
        require(len(group)==2,'two required models')
        ranking.append((sum(v['strict'] for v in group),min(v['minimum'] for v in group),
                        -sum(v['area'] for v in group),-i,mode))
    return max(ranking)[-1]


def input_check(out,maps,r,mode):
    folder=out/r['surface']/r['rule']/r['folder']
    layout=maps[r['site']]
    base=folder/r['name']
    log=load(base/'review.json')
    require(layout['hash']==r['map_sha']==run.g.footprint(layout['size'],layout['boxes']),'map')
    require(log['layout']==r['site'] and log['model']==r['model'] and
            list(map(list,sim.gc.plan(layout)[1]))==log['tasks'] and len(log['tasks'])==r['n'],'tasks')
    action=load(folder/'改动.json')
    require(action['sha']==sha(folder/'接近.npz') and action['mode']==mode,'intervention')
    with np.load(folder/'接近.npz') as f:l=f['log']
    with np.load(base/'trace.npz') as f:ob=f['observations'];u=f['requested']
    mask=abs(l[:,15]-l[:,12])>1.e-12
    require(len(l)==action['calls']==len(ob) and np.array_equal(l[:,0],ob[:,0]) and
        np.allclose(l[:,2:5],ob[:,2:5],rtol=0,atol=1.e-12) and np.array_equal(l[:,10:12],l[:,13:15]),'observable')
    require(np.all((ob[mask,17]==1)&(l[mask,1]==1)&(l[mask,10]>0)&(l[mask,8]>.024)&(l[mask,8]<.20)
        &(abs(l[mask,9])>np.deg2rad(1))) and np.array_equal(u[mask],l[mask,13:16])
        and np.max(abs(u[:,2]))<=.65,'permitted')
    for i in np.flatnonzero(mask):
        station,goal,h,inspect=log['tasks'][int(ob[i,1])]
        require(not inspect and list(l[i,5:8])==[*goal,h],'no inspection motion')
    return l,mask,log


def select(src,cam,out):
    y.locked(out,src,cam)
    rows=[]
    for mode in y.MODES:
        p=out/mode
        maps=load(p/'地图.json')
        require(maps==y.archive(src),'maps')
        for rec in load(p/'运行.json'):
            row,*_=score.score((p,cam,maps,rec))
            l,mask,log=input_check(p,maps,rec,mode)
            geo=[a['result'] for a in log['geometry'] if a['goal'][:2]==maps['P84']['points'][2]]
            remaining=[5-v['error_deg']-v['yaw_pad_deg'] for v in geo]
            if row['strict']:require(len(remaining)==2 and min(remaining)>=0,'third point')
            rows.append(dict(mode=mode,model=row['model'],strict=row['strict'],reason=row['reason'],
                minimum=min(remaining,default=-360.),arrive=remaining[0] if remaining else None,
                inspect=remaining[-1] if len(remaining)>1 else None,area=float(abs(l[:,15]-l[:,12]).sum()*.02),
                changed=int(mask.sum()),ms=row['end_ms'],trace=row['trace']))
    winner=choose(rows)
    require([r['model'] for r in rows]==['sr9','fit1']*3,'model count')
    score.csv_out(out/'选参.csv',rows)
    hashs={str((p/'运行.json').relative_to(out)):sha(p/'运行.json') for p in [out/m for m in y.MODES]}
    run.write(out/'迁移冻结.json',dict(ranking=sha(out/'选参.csv'),prior=sha(out/'冻结.json'),
        training=hashs,candidate=winner,rules=sha(Path(__file__)),apply=y.grid()))
    print('FROZEN',winner,rows,flush=True)


def apply(src,cam,out):
    y.locked(out,src,cam)
    frozen=load(out/'迁移冻结.json')
    require(sha(Path(__file__))==frozen['rules'] and frozen['prior']==sha(out/'冻结.json') and
        frozen['ranking']==sha(out/'选参.csv') and frozen['apply']==list(map(list,y.grid())),'selection')
    for f,k in frozen['training'].items():require(sha(out/f)==k,f)
    p=out/'迁移'
    y.setup(src,p,y.grid())
    jobs=[(p,cam,frozen['candidate'],j) for j in y.grid()]
    with y.ProcessPoolExecutor(6) as pool:records=list(pool.map(y.generate,jobs))
    run.write(p/'运行.json',records)


if __name__=='__main__':{'select':select,'apply':apply}[sys.argv[1]](*map(Path,sys.argv[2:]))
