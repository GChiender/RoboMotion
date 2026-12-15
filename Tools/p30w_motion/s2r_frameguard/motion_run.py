"""Calibrate on two C turns, freeze, then independently open other raw streams."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
from s2r_pairpath import cadence_run as old
from s2r_pairpath.cadence_inputs import pad,extra
from s2r_crossdepth.phase_run import real,records,extract,split,output,sha,require,base
from .motion import LEVELS,FIT,rank,MS
from .motion_body import integrate
from .motion_score import angles,compare,feedback
PIN='fb2fa312fd8e41534a3bd5e648cf46c1da9078a732a67a8ec5d29734e87d5e83'
SOURCE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_pairpath/cadence'

def verify():
    old.verify()
    manifest=SOURCE/'SHA256SUMS'
    require(sha(manifest)==PIN,'parent')
    for line in manifest.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(Path(p))==h,p)

def run(job):
    case,mode,pct=job
    key,r,a,parts=split(case)
    z,_,grid,receipt=integrate(key,r,a,pct,mode)
    tag=dict(key=key,mode=mode,pct=pct)
    model={**tag,**receipt}
    if mode=='native' and key in (*FIT,'C448','D1'):
        row,=[x for x in real.load_rows(SOURCE/'正式/复演.csv') if x['key']==key]
        require(all(str(model[k])==val for k,val in row.items()),'parent state')
    rows={'运行':[model],'转向':[],'边沿':[],'逐轴':[],'整场':[],'侧移':[]}
    for clip,on,off in parts:
        trial=dict(**tag,clip=clip)
        if key not in (*FIT,'C448','D1'):
            metric=angles(trial,r,z,grid,on,off+200*MS)
            joint,axes=feedback(trial,a,r,z,grid,on,off+200*MS)
            rows['侧移'].append(dict(**metric,**joint))
            rows['逐轴']+=axes
            continue
        stats,events=compare(trial,r,z,grid,on,off)
        joint,axes=feedback(trial,a,r,z,grid,on,off+400*MS)
        stats.update(joint)
        rows['转向'].append(stats)
        rows['边沿']+=events
        rows['逐轴']+=axes
    if case is None:
        board=angles(tag,r,z,grid,grid[0],grid[-1])
        rows['整场'].append(board)
    print(key,mode,pct,receipt['steps'],flush=True)
    return rows

def batch(pool,cases,arms):
    blocks=list(pool.map(run,[(c,m,p) for c in cases for m,p in arms]))
    return {k:sum([v[k] for v in blocks],[]) for k in blocks[0]}

def launch(destination):
    verify()
    destination.mkdir(parents=True,exist_ok=False)
    jobs,manifest=records()
    fit=[extract(*job)[:5] for job in jobs if job[0]['clip'] in FIT]
    require(tuple(x[0] for x in fit)==FIT,'fit order')
    with ProcessPoolExecutor(5) as pool:
        arms=[('both' if p else 'native',p) for p in LEVELS]
        rows=batch(pool,fit,arms)
        scores=rank(rows['转向'])
        output(destination,'标定',rows['转向'])
        output(destination,'排名',scores)
        best,second=[x['pct'] for x in scores if x['pct']][:2]
        checks=list(dict.fromkeys([('native',0),('both',best),('both',second),('both',-best),('both',0),('long',best)]))
        cfg=dict(parent=PIN,fit=FIT,candidate=best,second=second,overall=scores[0]['pct'],checks=checks,
                 table_sha=sha(destination/'标定.csv'),rank_sha=sha(destination/'排名.csv'))
        path=destination/'冻结.json'
        path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
        digest=sha(path)
        print('LOCK',cfg['overall'],best,second,flush=True)
        frozen=json.loads(path.read_text())
        checks=[tuple(x) for x in frozen['checks']]
        # Resolve the designated transfer and counterexample records only after committing the grid.
        bonus=extra('C448',fit[0][4],manifest)
        others=[extract(*job)[:5] for job in jobs if job[0]['clip'] not in FIT]
        cursor=[]
        for cases,models in [([None,bonus],checks),(fit,[x for x in checks if x not in arms]),(others,checks[:2])]:
            out=batch(pool,cases,models)
            for k,v in out.items():rows[k]+=v
        require(sha(path)==digest,'commit')
        _,r,a,parts=split(None)
        pad(manifest,r)
        for n,on,off in parts:
            j=r['pad_t'].searchsorted(on,'right')-1
            expected=r['cmd'][r['cmd_t'].searchsorted(on)]
            require(np.array_equal(r['pad'][j],expected) and not r['pad'][j-1].any(),'pad')
            cursor.append(dict(clip=n,cmd_ns=on,stop_ns=off,pad_ns=int(r['pad_t'][j]),
                      pad_ms=(on-r['pad_t'][j])/MS,yaw=expected[2]))
        output(destination,'手柄',cursor)
        for k,items in rows.items():output(destination,k,items)
        (destination/'来源.json').write_text(json.dumps(dict(frozen=digest,source=manifest),sort_keys=True,
                                        ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':launch(Path(sys.argv[1]))
