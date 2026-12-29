"""Replay a prescribed history. Switch only the stated feedback path, never the physical state."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
import sys
import numpy as np
from measure import ROOT,rows,tl,warm,Limited,sim,Profile
from contact_diag import Interval,FIELDS
from settled_spin import Settled
from angle_control import Spin
from core_v03.controller import FORE,Q_STAND
from review import check,load_trace,close

class NoHip(Spin):
    """Without the fore/aft hip unloading in either part of the brake."""
    _analytic=Profile._analytic

class StandOnly(Settled):
    _analytic=Profile._analytic

VARIANTS={'old':Limited,'no_modal':NoHip,'brake':Spin,'stand':StandOnly,'new':Settled}

def cases():
    return list(product(('rebound','near','mirror','room'),('old','new'),VARIANTS))

def simulate(job):
    case,history,variant=job
    folder=ROOT/('reference' if history=='old' else 'verified/feedback')
    data=load_trace(folder/(case+'.npz'))
    j,k=int(data['start']),int(data['off'])
    mu=.5 if case=='room' else .9
    request=np.r_[data['request'][:k],np.zeros(200)]
    ctrl=VARIANTS[variant]
    w=warm(mu,[],ctrl)
    old=sim.Recorder(w,len(request))
    angles=[];wheels=[]; loads=[]
    begin=0.0
    timeline=[]
    for i,z in enumerate(request):
        record=None
        if k<=i<k+24:
            record=Interval(w,mu)
            v=w.data.qvel.copy()
            def sample(m,d):
                old.sample(m,d)
                record.add(m,d,v)
                v[:]=d.qvel
            w.contact_callback=sample
        if i==k:
            begin=FORE@(w.q_sample[:4]-Q_STAND[:4])/4
        old.tick(z,i>=k)
        if record:
            w.contact_callback=old.sample
            record.finish(w)
            loads.append(record.total)
        if variant==history and i<len(data['request']):
            np.testing.assert_array_equal(w.mit,data['mit'][i])
        if i>=k:
            angles.append(FORE@(w.q_sample[:4]-Q_STAND[:4])/4)
            wheels.append(w.dq_sample[12:].copy())
    d=old.finish()
    w.contact_callback=None
    check(np.array_equal(d['request'],request),'source')
    np.testing.assert_array_equal(d['mit'][:,:,:][0,:,3:],data['mit'][0,:,3:])
    np.testing.assert_array_equal(d['mit'][:k+75,:,3:],data['mit'][:,:,3:])
    total=np.stack(loads).sum(axis=(0,1))
    p=dict(zip(FIELDS,total,strict=True))
    close(p['rolling_z']+p['side_z'],p['angular_z'],'angular impulse balance')
    y=np.degrees(np.unwrap(d['yaw']))
    target={'rebound':175,'near':75,'mirror':175,'room':50}[case]*np.degrees(.02*-request[0])
    v,omega=np.split(d['body'][-1000:,:6],2,axis=1)
    return dict(case=case,input_history=history,feedback=variant,
        command_hash=sha256(request.tobytes()).hexdigest(),prefix_hash=sha256(d['mit'][:k].tobytes()).hexdigest(),
        release_s=.02*(k-j),initial_gyro=d['gyro'][k,2],initial_hip_rad=begin,hip_480_rad=angles[23],
        release_error=y[k]-y[j]-target,change_480_deg=y[k+24]-y[k],
        change_1500_deg=np.median(y[k+50:k+75])-y[k],
        error_1500_deg=np.median(y[k+50:k+75])-y[j]-target,
        error_4000_deg=np.median(y[-25:])-y[j]-target,
        quiet500=int(max(np.linalg.norm(v,axis=1))<.03 and max(np.linalg.norm(omega,axis=1))<.06),
        pre=int((abs(d['pre'])>=15).sum()),wheel=int((abs(d['mit'][:,12:,1])>=15).sum()),clips=d['clips'].sum(),
        peak_wz=abs(d['body'][:,5]).max(),
        tangential_roll_m_s=p['slip_roll']/p['jz'],tangential_side_m_s=p['slip_side']/p['jz'],
        normal_ns=p['jz'],yaw_nms=p['angular_z'],rolling_nms=p['rolling_z'],side_nms=p['side_z'])
def validate(d):
    check(len(d)==len(cases()) and {(r['case'],r['input_history'],r['feedback'])for r in d}==set(cases()),'missing controls')
    for c,h in product(('rebound','near','mirror','room'),('old','new')):
        group={r['feedback']:r for r in d if r['case']==c and r['input_history']==h}
        check(len(set(r['command_hash']for r in group.values()))==1,'retimed a paired trial')
        for x,y in [('brake','new'),('no_modal','stand')]:
            check(group[x]['prefix_hash']==group[y]['prefix_hash'],'counterfactual changed pre-release trace')
    return d
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[2]))as pool:
        d=validate(list(pool.map(simulate,cases())))
    tl.table(ROOT/sys.argv[1],d)
    for r in d:
        if r['case']=='rebound':
            print(r['input_history'],r['feedback'],*(round(r[k],4)for k in ('initial_hip_rad','release_error','change_480_deg','change_1500_deg','error_4000_deg','tangential_side_m_s','clips')))
