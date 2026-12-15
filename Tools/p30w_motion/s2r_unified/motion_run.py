"""Fit a strictly C-only COM grid. Score the locked choice and controls on D."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, sys
import mujoco as mj
import numpy as np

from s2r_frameguard import motion_run as prior
from s2r_frameguard.motion_score import angles,compare,feedback
from s2r_crossdepth.phase_run import real,records,extract,split,output,sha,require,base,MS
from s2r_jointpatrol.turn_score import whole,turns,span
from s2r_pivot.grip_stream import URDF_DIGEST
from .motion import FIT,LEVELS,rank,brake
from .motion_body import simulate
from .motion_detail import segments

PARENT=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_frameguard/motion'
PIN='2129e7baa1764f57c408b72d9cdd8241b2fc265f514236da5f02c16fdc2f507e'

def check():
    prior.verify()
    path=PARENT/'SHA256SUMS'
    require(sha(path)==PIN,'parent')
    for line in path.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(Path(p))==h,p)

def coast(r,a,z,grid,off):
    mt=r['raw_target_send_ns']
    q=span(mt,off-10*MS,off+400*MS,4*MS)
    indices=base.order(r['joint_names'],a['names'])[-4:]
    at=brake(mt[q],r['raw_target'][q][:,indices,:6],off)
    switch,=[int(x[1]) for x in z['events'] if off<=x[1]<off+400*MS]
    bounds=np.array([at,at+100*MS,at+400*MS])
    it=r['raw_imu_send_ns']
    ix=span(it,at,bounds[-1],10*MS)
    actual=turns.angles(it[ix],r['raw_imu'][ix,6:10],bounds)
    pred=turns.angles(grid,z['history'][:,[4,5,6,3]],bounds)
    delta=pred-actual
    return dict(mit_ns=at,sim_ns=switch,brake_lag_ms=(switch-at)/MS,brake_real=actual.sum(),
                brake_sim=pred.sum(),brake_abs=abs(delta.sum()),first100=delta[0],last300=delta[1])

def run(job):
    case,direction,mm=job
    key,r,a,parts=split(case)
    z,grid,receipt,normals=simulate(key,r,a,parts,direction,mm)
    tag=dict(key=key,direction=direction,mm=mm)
    if not mm:
        old,=[x for x in real.load_rows(PARENT/'正式/运行.csv') if x['key']==key and x['mode']=='native']
        require(all(str(v)==old[k] for k,v in receipt.items() if k in old and k!='protected'),'baseline '+key)
    rows={'运行':[{**tag,**receipt}],'载荷':normals,'转向':[],'边沿':[],'逐轴':[],
          '侧移':[],'整场':[],'全场逐轴':[],'分段':[]}
    for clip,on,off in parts:
        trial=dict(**tag,clip=clip)
        rotation=key in (*FIT,'C448','D1')
        end=off+(400 if rotation else 200)*MS
        joint,axes=feedback(trial,a,r,z,grid,on,end)
        rows['逐轴']+=axes
        if not rotation:
            metric=angles(trial,r,z,grid,on,end)
            rows['侧移'].append(dict(**metric,**joint))
            continue
        stats,events=compare(trial,r,z,grid,on,off)
        stats.update(joint,**coast(r,a,z,grid,off))
        stats.update({x['edge']+'_ms':x['error_ms'] for x in events})
        rows['转向'].append(stats)
        rows['边沿']+=events
    if case is None:
        legacy=whole(tag,z,r,a,rows['全场逐轴'])
        raw=angles(tag,r,z,grid,grid[0],grid[-1])
        require(legacy['corrections']==0 and legacy['state_sha']==receipt['state'],'continuous D')
        rows['整场'].append(dict(**legacy,yaw200=raw['yaw_deg'],raw_count=raw['n']))
        rows['分段']=segments(tag,r,a,grid,z,parts,rows['转向'],legacy)
        if not mm:
            reference=[x for x in real.load_rows(PARENT/'正式/制动.csv') if x['arm']=='base']
            for x,y in zip(rows['转向'],reference,strict=True):
                require(abs(x['brake_abs']-float(y['abs_deg']))<1e-9,'legacy coast')
            ref,=[x for x in real.load_rows(PARENT/'正式/整场对照.csv') if x['mode']=='native']
            require(legacy['yaw_rmse_deg']==float(ref['yaw50']),'legacy yaw')
    print(key,direction,mm,receipt['steps'],flush=True)
    return rows

def batch(pool,jobs):
    blocks=list(pool.map(run,jobs))
    return {k:sum([q[k] for q in blocks],[]) for k in blocks[0]}

def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')

def launch(dest):
    check()
    dest.mkdir(parents=True,exist_ok=False)
    jobs,manifest=records()
    fit=[extract(*j)[:5] for j in jobs if j[0]['clip'] in FIT]
    require(tuple(x[0] for x in fit)==FIT,'C split')
    with ProcessPoolExecutor(4) as pool:
        rows=batch(pool,[(c,'y',mm) for c in fit for mm in LEVELS])
        ranking=rank(rows['转向'])
        output(dest,'标定',rows['转向'])
        output(dest,'排名',ranking)
        choice=next(r['mm'] for r in ranking if r['mm'] and r['eligible'])
        arms=[('y',0),('y',choice),('y',-choice),('x',choice)]
        cfg=dict(parent=PIN,urdf=URDF_DIGEST,fit=FIT,chosen=choice,overall=ranking[0]['mm'],
                 arms=arms,table=sha(dest/'标定.csv'),ranking=sha(dest/'排名.csv'),
                 mujoco=mj.__version__,numpy=np.__version__,independent=False,hardware=False)
        save(dest/'冻结.json',cfg)
        digest=sha(dest/'冻结.json')
        print('LOCK',choice,ranking[0]['mm'],digest,flush=True)
        frozen=json.loads((dest/'冻结.json').read_text())['arms']
        extra=prior.extra('C448',fit[0][4],manifest)
        others=[extract(*j)[:5] for j in jobs if j[0]['clip'] not in FIT]
        plan=[(case,*pair) for case in [None,extra] for pair in frozen]
        plan+=[(case,*pair) for case in others for pair in frozen[:2]]
        plan+=[(case,*frozen[-1]) for case in fit]
        secondary=batch(pool,plan)
        for name,items in secondary.items():rows[name]+=items
    require(sha(dest/'冻结.json')==digest,'changed selection')
    _,r,_,parts=split(None)
    prior.pad(manifest,r)
    for clip,on,off in parts:
        j=r['pad_t'].searchsorted(on,'right')-1
        require(np.array_equal(r['pad'][j],r['cmd'][r['cmd_t'].searchsorted(on)]) and
                not r['pad'][j-1].any(),'gamepad transition')
    save(dest/'来源.json',dict(frozen=digest,source=manifest))
    for k,v in rows.items():output(dest,k,v)
    print('ROWS',{k:len(v) for k,v in rows.items()})

if __name__=='__main__':launch(Path(sys.argv[1]))
