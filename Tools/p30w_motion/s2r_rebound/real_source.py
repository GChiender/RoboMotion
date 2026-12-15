"""Rebuild the P30W board clocks and the historical SR9/full forecasts."""
from pathlib import Path
import json
import numpy as np
from functools import partial
from tempfile import TemporaryDirectory
from unittest.mock import patch
from s2r_driveclock import recording as rec,plant
from s2r_transfer import sessions as src
from s2r_passage import ground_raw
from s2r_sweep.clock_math import jumps
from s2r_station.timing_math import pulses
from s2r_station.lateral_math import held as asof
from .real_math import need,M,changed,sealed
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_rebound/real'
STEP=M//2
TURNS=('D1L','D1R','D2L','D2R')
sha=src.sha

def cases():
    jobs,files=rec.records()
    index=rec.lat.INDEX
    rows=rec.real.load_rows(index/'脉冲.csv')
    for job in jobs:
        name,on,off,r,a,perm,gaps,_=rec.extract(*job)
        row=job[0]
        assert row['clip']==name
        yield name,r,a,perm,[(name,row)],files
    _,r,a,brakes=rec.sim.archive('D12')
    perm=rec.order(r['joint_names'],a['names'])
    rows=[x for x in rows if x['clip']=='D' and int(x['pulse'])>=7]
    need([int(x['leave_ns']) for x in rows]==list(brakes.values()),'D clock')
    yield 'D1',r,a,perm,list(zip(TURNS,rows,strict=True)),{str(p.relative_to(src.BASE)):v for p,v in ground_raw.PINS.items() if p in
             (ground_raw.PAD,ground_raw.D/'备份/全场母源.npz')}

def handle(r,n,on,off):
    if n not in TURNS:return None,None,None
    pt,u=r['pad_t'],r['pad']
    i,j=min(pulses(u),key=lambda pair:abs(pt[pair[0]]-on))
    need(i>0 and j<len(pt) and abs(pt[i]-on)<65*M and abs(pt[j]-off)<65*M and not u[i:j,:2].any(),'wrong pad')
    dt=np.diff(pt[i-1:j+1])
    need(dt.min()>0,'pad backwards')
    return int(pt[j-1]),int(pt[j]),dt.max()/M

def event(r,perm,name,row):
    on,off,brake=map(int,[row['start_ns'],row['stop_ns'],row['leave_ns']])
    end=brake+150*M
    t,c=r['cmd_t'],r['cmd']
    next_cmd=sealed(t,c,on,off,end)
    left,j=t.searchsorted([on,off])
    label='yaw' if c[left:j,2].any() else 'mixed' if c[left:j,0].any() and c[left:j,1].any() else 'forward' if c[left:j,0].any() else 'lateral'
    p0,pad,gap=handle(r,name,on,off)
    mt,m=r['raw_target_send_ns'],r['raw_target'][:,perm]
    maximum={}
    for k,v,lim in [('cmd',t,50),('mit',mt,4),('state',r['send_ns'],4),('imu',r['raw_imu_send_ns'],10)]:
        s,e=v.searchsorted([off-200*M,end])
        h=np.diff(v[s-1:e+1])
        need(s>0 and e<len(v) and 0<h.min()<=h.max()<=lim*M,k)
        maximum[k+'_gap_ms']=h.max()/M
        if k=='mit':
            need(jumps(m[s-1:e+1])==0,'counter')
            need(changed(v[s-1:e+1],m[s-1:e+1],off,lim*M)==brake,'edge')
    prev=mt[mt.searchsorted(brake)-1]
    return dict(clip=name,session='D' if name in TURNS else 'C',kind=label,on=on,off=off,brake=brake,
         next_cmd=next_cmd,brake_ms=(brake-off)/M,previous_cmd=t[j-1],previous_mit=prev,
         pad_off=pad,pad_previous=p0,pad_gap_ms=gap,pad_to_cmd_ms=(off-pad)/M if pad else None,
         before_x=c[j-1,0],before_y=c[j-1,1],before_w=c[j-1,2],**maximum)

def forecast(job):
    key,r,a,order,rows,files=job
    events=[event(r,order,n,row) for n,row in rows]
    for e in events:
        e['fork']=(e['brake']-120*M-a['t'][0])//STEP
    with patch.object(plant,'TemporaryDirectory',partial(TemporaryDirectory,dir=HERE)):
        z,state,prior=plant.predict(key,r,a,{e['fork'] for e in events})
    if key=='D1':
        baseline=rec.sim.free.original('D12','full')
        np.testing.assert_array_equal(z['history'][::40],baseline['x'])
        np.testing.assert_array_equal(z['mit'],baseline['mit'])
    for e in events:
        off=e['off']
        e.update(start=a['t'][0],seed=prior,sim_brake=changed(z['tick'],z['mit'],off,10*M))
        e['sim_ms']=(e['sim_brake']-off)/M
        e['error_ms']=(e['sim_brake']-e['brake'])/M
    return events,z,state

if __name__=='__main__':
    for job in cases():
        try:
            for e in forecast(job)[0]:print(e,flush=True)
        except Exception as ex:
            import traceback
            print(job[0],ex)
            traceback.print_exc()
