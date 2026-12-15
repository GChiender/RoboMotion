"""Cross-check a *single* effort offset against fixed historical P30W records."""
from pathlib import Path
from functools import reduce
import csv
import json
import sys
import numpy as np
from s2r_recovery import time_replay as q
from s2r_clock import edge as e
from s2r_visibility.brake_clock import report
from s2r_horizon.drive import delays
from . import phase_math as m, phase_sensitivity as sensitivity

ROOT=Path(__file__).resolve().parents[3]
UP=ROOT/'unit_tests/task_p30w_s2r_vantage/contact/正式'
PLAN=ROOT/'unit_tests/task_p30w_s2r_sentinel/phase/plan.md'
PIN='17371d75e32f5dd677b253f00634b8aa82e107e8ad0d985457d0a6c4a07337df'
GRID=np.arange(-16,17)*.25
EVENTS=q.TRAIN+q.REVIEW
WHEELS=('FL','FR','RL','RR')
PREFIX=((-2000,-1000),(-990,-10))


def upstream():
    m.require(e.sha(UP/'回执.json')==PIN,'receipt')
    hashes=json.loads((UP/'回执.json').read_text())['hashes']
    m.require(all(e.sha(UP/f)==v for f,v in hashes.items()),'upstream changed')
    data={}
    for tag in ('开发','复查'):
        data.update(json.loads((UP/(tag+'冻结.json')).read_text())['inputs'])
    return data


def read(tag):
    rows=[]
    for part in ('开发','复查'):
        with (UP/(part+tag+'.csv')).open(encoding='utf-8-sig') as f:
            rows.extend(csv.DictReader(f))
    return rows


def records(main,old,expected):
    samples={};signals={};receipts={};profiles={}
    for k,r,j,order,path in q.events(main,old):
        if k not in EVENTS:continue
        at=r['target_board_ns'][j]
        digest=e.sha(path)
        m.require(digest==expected[k]['sha'] and at==expected[k]['at'],'source')
        np.testing.assert_array_equal(r['target'][j-1:j+1][:,order[-4:],4],[[3]*4,[5]*4])
        clocks={};gaps={}
        for key in ('state','target','imu'):
            t=(r[key+'_board_ns']-at)/1e6
            clocks[key]=t
            gap=np.diff(t[(t>=-2015)&(t<=205)])
            m.require(gap.min()>0 and gap.max()<=(6 if key=='imu' else 4),'gap')
            gaps[key]=dict(max_ms=gap.max(),median_ms=np.median(gap),hz=1000/gap.mean())
        receipts[k]=dict(sha=digest,at=at,timing=gaps)
        t,x=clocks['state'],clocks['target']
        ok=(t>=-2010)&(t<=205)
        st=r['state'][ok][:,order]
        m.require(np.all(st[:,:,5]==4096) and np.all(st[:,:,6]==0),'axis health')
        t=t[ok]
        cut=t<0
        ti=t[cut]
        ids=x.searchsorted(ti[:,None]-delays('full')[None,:]*.5,'right')-1
        m.require(ids.min()>=0 and x[ids].max()<0 and ti[-1]>=-4,'causal')
        pred=report(r['target'][ids,order],st[cut])
        profiles[k]=sensitivity.curves(ti,st[cut],x,r["target"][:,order],pred)
        samples[k]=(ti,pred,st[cut,:,2])
        signals[k]=(t,2*st[:,12:,2])
    m.require(set(samples)==set(EVENTS),'coverage')
    return samples,signals,receipts,profiles


def profile(samples,out,labels):
    rows=[];scores=[]
    for k in EVENTS:
        for lo,hi in PREFIX:
            errs=np.array([m.error(*samples[k],d,lo,hi) for d in GRID])
            for d,v in zip(GRID,errs):
                rows.append(dict(case=k,left_ms=lo,right_ms=hi,offset_ms=d,
                                 wheels=v[12:].mean(),legs=v[:12].mean(),**dict(zip(labels,v,strict=True))))
            if k in q.TRAIN and lo==-2000:
                scores.append(errs[:,12:].mean(axis=1))
    fixed=m.offset(GRID,scores)
    loo=[m.offset(GRID,scores[:i]+scores[i+1:]) for i in range(4)]
    e.table(out/'前史.csv',rows)
    return fixed,loo


def key(r):
    return r['case'],int(r['slot']),int(r['given']),r['wheel_axis']


def gap(low,high,target,y):
    return max(0.,low-max(.95*y,1.05*y)-target,target-high+min(.95*y,1.05*y))


def evaluate(pieces,x):
    return next((a*x+b)*x+c for l,h,a,b,c in pieces if l<=x<=h)


def solve(signals,fixed,out):
    prior={(key(r),int(r['offset_ms'])):r for r in read('时移')}
    contacts={key(r):r for r in read('接触') if int(r['start_ms'])==50 and int(r['end_ms'])==80}
    m.require(len(contacts)==1024 and len(prior)==9216,'grid size')
    intervals={};rows=[]
    for radius in (4,10):
        curves={(k,w):m.curve(t,x[:,i],radius) for k,(t,x) in signals.items() for i,w in enumerate(WHEELS)}
        for idx,r in contacts.items():
            k,slot,given,w=idx
            curve=curves[k,w]
            y=float(r['real_effort2'])
            low=float(r['wide_low'])+max(.95*y,1.05*y)
            high=float(r['wide_high'])+min(.95*y,1.05*y)
            target=float(r['sim_contact'])
            if radius==4:
                for j in range(-4,5):
                    p=prior[idx,j]
                    value=evaluate(curve,j)
                    m.require(abs(value-float(p['shift_effort']))<1e-9 and
                              abs(gap(low,high,target,value)-float(p['gap']))<1e-9,'anchor')
            need=m.inverse(low,high,target)
            possible=m.solve(curve,*need)
            intervals[(radius,*idx)]=possible
            minimum,maximum=m.extrema(curve)
            floor=0. if possible else min(gap(low,high,target,v) for v in (minimum,maximum))
            m.require(bool(possible)==(floor<1e-10),'nonempty check')
            rows.append(dict(case=k,slot=slot,given=given,wheel=w,radius_ms=radius,
                min_mean=minimum,max_mean=maximum,needed_lo=need[0],needed_hi=need[1],
                gap0=gap(low,high,target,evaluate(curve,0)),
                gap4=gap(low,high,target,evaluate(curve,4)),
                gap_fixed=gap(low,high,target,evaluate(curve,fixed)),
                floor_Nm=floor,possible_ms=json.dumps(possible)))
    e.table(out/'连续区间.csv',rows)
    return intervals


def common(intervals,out):
    rows=[]
    groups={**{k:(k,) for k in EVENTS},'dev':q.TRAIN,'review':q.REVIEW,'all':EVENTS}
    for radius in (4,10):
        for name,cases in groups.items():
            for slot in range(16):
                for wheel,wheels in [('RL',['RL']),('all',WHEELS)]:
                    for mode,branches in [('auto',[0]),('given',[1]),('both',[0,1])]:
                        sets=[intervals[radius,k,slot,b,w] for k in cases for b in branches for w in wheels]
                        result=reduce(m.joint,sets)
                        rows.append(dict(scope=name,radius_ms=radius,slot=slot,wheel=wheel,
                                    mode=mode,count=len(sets),feasible=int(bool(result)),
                                    common_ms=json.dumps(result)))
    e.table(out/'共同约束.csv',rows)


def compare(out):
    ref=[r for r in read('分轴') if int(r['slot'])==0]
    m.require(len(ref)==304,'axis count')
    names=list(dict.fromkeys(r['axis'] for r in ref))
    m.require(len(names)==19 and names[-3:]==['wx','wy','wz'],'axis names')
    rows=[]
    for i,name in enumerate(names):
        for given in (0,1):
            records={r['case']:r for r in ref if r['axis']==name and int(r['given'])==given}
            errors={k:float(records[k]['rmse']) for k in EVENTS}
            limit=.02 if i<12 else (.15 if i<16 else .05)
            rows.append(dict(axis=name,given=given,unit=records['D1L']['unit'],screen=limit,
                        dev_pass=sum(errors[k]<=limit for k in q.TRAIN),
                        review_pass=sum(errors[k]<=limit for k in q.REVIEW),
                        absolute_latency_ms='unverified',**errors))
    e.table(out/'分轴.csv',rows)
    return names[:16]


def audit(main,old,out):
    expected=upstream()
    out.mkdir()
    samples,signals,inputs,profiles=records(main,old,expected)
    labels=compare(out)
    fixed,loo=profile(samples,out,labels)
    common(solve(signals,fixed,out),out)
    receipt=dict(diagnostic=sensitivity.summary(profiles,out),device='P30W-C0-HW0D3',upstream=PIN,inputs=inputs,prior_offset_ms=0,
                 dev_offset_ms=fixed,dev_leave_one_ms=loo,command_lag_ticks=delays('full').tolist(),
                 command_lag_unit='ticks of 0.5 ms',rechecked=9216,plan=e.sha(PLAN),applied=False,
                 source={f.name:e.sha(f) for f in sorted(Path(__file__).parent.glob('phase_*.py'))},
                 hashes={f.name:e.sha(f) for f in sorted(out.glob('*.csv'))})
    e.write(out/'回执.json',receipt)
    print('dev',fixed,'leave one out',loo)


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
