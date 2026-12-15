"""P30W-C0-HW0D3: hold the drive, loss cap, initial state, contact and clocks fixed."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_vantage import contact_roll as old
from s2r_vantage.contact_roll import e,g,mj,p,q,s,NS
from .wheel_math import GRID,choose,set_loss,require

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'unit_tests/task_p30w_s2r_refuge/wheel'
UP=ROOT/'unit_tests/task_p30w_s2r_vantage/contact/正式'
PIN='17371d75e32f5dd677b253f00634b8aa82e107e8ad0d985457d0a6c4a07337df'
GROUP={'dev':'开发','review':'复查'}


def files(path):
    return {i.name:e.sha(i) for i in sorted(path.iterdir()) if i.is_file()}


def text(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def manifest():
    paths=[Path(__file__),Path(__file__).with_name('wheel_math.py'),WORK/'plan.md']
    return dict(source={a.name:e.sha(a) for a in paths},prior=PIN,versions=old.versions_now())


def verify(lock,out):
    require(lock['manifest']==manifest() and all(e.sha(out/k)==v for k,v in lock['files'].items()),'changed')


def read_event(job):
    case,main,cc,group,tag,out,expected,anchors=job
    direct=case not in q.C
    path=main if direct else cc/(q.C[case]+'.npz')
    raw=q.load(path,direct)
    at=expected['at']
    j=raw['target_board_ns'].searchsorted(at)
    require(raw['target_board_ns'][j]==at and e.sha(path)==expected['sha'],'raw')
    pre=s.history.cut(raw,at)
    with np.load(old.checked(old.OLD/group/(case+'.npz'))) as f:
        prior=dict(f)
    with np.load(old.checked(old.OLD/group/(case+'_given.npz'))) as f:
        stored=f['a54_given_tape']
    with np.load(old.checked(old.OLD/group/(case+'_measured.npz'))) as f:
        ref=dict(f)
    order=prior['order']
    require(prior['at']==ref['at']==at and [e.AXES[i] for i in order]==list(prior['axes']),'axes')
    np.testing.assert_array_equal(raw['target'][j-1:j+1][:,order[-4:],4],[[3]*4,[5]*4])
    lag,err,phase,pair,profile,h=s.prefix(pre,at,order)
    np.testing.assert_array_equal(lag,prior['lag'])
    np.testing.assert_array_equal(profile,prior['profile'])
    t=at+p.td[:-1,None]-lag[None,:]*s.T
    clock=raw['target_board_ns']
    idx=clock.searchsorted(t,'right')-1
    require(idx.min()>=0 and (t-clock[idx]).max()<4*NS,'tape support')
    tape=raw['target'][idx,order,:6]
    np.testing.assert_array_equal(tape,stored)
    full={}
    for stream in ('state','imu'):
        t=raw[stream+'_board_ns']-at
        data=raw[stream] if stream=='imu' else raw[stream][:,order]
        sel=(t>=-10*NS)&(t<=210*NS)
        full[stream+'_ns']=t[sel]
        full[stream]=data[sel]
        sel=(t>0)&(t<=200*NS)
        np.testing.assert_array_equal(ref[stream+'_ns'],t[sel])
        np.testing.assert_array_equal(ref[stream],data[sel])
    obs=old.series(raw,order,lag,at,-10,210)
    return prior,ref,full,obs,order,lag,pair,profile,h,tape


def simulate(job):
    case,main,cc,group,tag,out,expected,anchors=job
    prior,ref,full,obs,order,lag,pair,profile,h,tape=read_event(job)
    eng=p.s.world();origin=eng.world.model
    forward=p.y.f.forecast;wrench=p.g.wrench
    samples=dict(t=ref['state_ns'],raw=ref['state'][:,12:,:3])
    scores=[];axes=[];loads=[]
    for given in (0,1):
        def run(*args):
            with patch.object(p.g,'wrench',wrench):
                return forward(*args,frozen=tape if given else None)
        def do():
            with patch.object(p.y.f,'forecast',run):
                return old.flt.candidate(eng,expected['at'],order,list(prior['axes']),prior['par'],
                                         h,profile,pair,lag,10.)
        for slot,values in enumerate(GRID):
            params,ids=old.setup(eng,origin,.7,1.5,3.)
            set_loss(eng.world.model,eng.world.vi[-4:],values)
            z,clip=old.capture(eng.world,.7,ids,do)
            require(not clip,'saturation')
            if given:np.testing.assert_array_equal(z['tape'],tape)
            key=dict(group=group,case=case,slot=slot,time_ms=values[0],impedance=values[1])
            row,points=old.evaluate('a54',key,'full',given,z,ref,clip)
            row.update(trace=p.y.digest(*(z[c] for c in ('dense','commands','loads','tape','balance','cone'))))
            if not slot:
                oldrow=anchors[case,given]
                require(oldrow['trace']==row['trace'] and float(oldrow['wheel'])==row['wheel'],'baseline')
            scores.append(row);axes.extend(points)
            summary=old.audit(dict(**key,given=given),z,obs,full,prior['par'],params)
            loads.extend(summary)
            k=f'x{given}_{slot}'
            samples[k+'_vel']=g.sample(p.td,z['dense'][:,38:42],ref['state_ns'])
            samples[k+'_q']=g.sample(p.td,z['dense'][:,22:26],ref['state_ns'][[0,-1]])
            samples[k+'_balance']=z['balance']
    with (out/(case+'.npz')).open('xb')as f:np.savez_compressed(f,**samples)
    print(case,len(scores),'rollouts',flush=True)
    return scores,axes,loads


def batch(main,cc,out,group):
    require(e.sha(UP/'回执.json')==PIN,'prior receipt')
    tag=GROUP[group];cases=q.TRAIN if group=='dev' else q.REVIEW
    if group=='dev':out.mkdir()
    else:verify(text(out/'开发冻结.json'),out)
    prior=text(UP/'回执.json')
    for name in [tag+'转向.csv',tag+'冻结.json',*[k+'.npz' for k in cases]]:
        require(e.sha(UP/name)==prior['hashes'][name],'upstream')
    record=text(UP/(tag+'冻结.json'))
    require(record['versions']==old.versions_now(),'legacy')
    anchors={(r['case'],int(r['given'])):r for r in table(UP/(tag+'转向.csv')) if int(r['slot'])==0}
    jobs=[(k,main,cc,group,tag,out,record['inputs'][k],anchors) for k in cases]
    scores=[];axes=[];loads=[]
    with ProcessPoolExecutor(2) as pool:
        for rows,points,torques in pool.map(simulate,jobs):
            scores.extend(rows);axes.extend(points);loads.extend(torques)
    require(len(scores)==88 and len(axes)==1672 and len(loads)==1056,'coverage')
    e.table(out/(tag+'指标.csv'),scores)
    e.table(out/(tag+'逐轴.csv'),axes)
    e.table(out/(tag+'力矩.csv'),loads)
    result=dict(manifest=manifest(),inputs=record['inputs'],files=files(out),n=len(scores),exact=len(anchors))
    if group=='dev':
        rows=[r for r in scores if r['given']==0]
        result.update(chosen=choose(rows,cases),leave_one={k:choose([r for r in rows if r['case']!=k],
                     [v for v in cases if v!=k]) for k in cases})
        print('dev',result['chosen'],result['leave_one'])
    e.write(out/(tag+'冻结.json'),result)


if __name__=='__main__':
    batch(*map(Path,sys.argv[1:4]),sys.argv[4])
