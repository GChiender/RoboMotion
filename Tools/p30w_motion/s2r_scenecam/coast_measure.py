"""Post-hoc scoring at the old board timestamps. No signal is time-shifted for a better fit."""
from pathlib import Path
import csv
import numpy as np
from s2r_jointpatrol import turn_score as prior
from s2r_jointpatrol.turn_clock import WAIT,MS,STEP,asof
from s2r_prefix import turns,score
from s2r_passage.ground_math import span
from .coast_run import rule,require,sim,setting,OLD


def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def check_previous(whole,axes,brakes):
    for name,rows,keys in (('全程',whole,()),('逐轴',axes,('axis',)),('制动',brakes,('event',))):
        def key(row):return tuple(row[k] for k in ('sequence','arm',*keys))
        old={key(row):row for row in read(OLD/'正式'/(name+'.csv'))}
        for row in rows:
            if row['arm'] not in ('base','online','delay5','first1','first2','first3'):continue
            expected=old[key(row)]
            for field,value in expected.items():
                if field not in row:raise ValueError('omitted reference field')
                actual=row[field]
                if isinstance(actual,str) or actual is None:
                    require((actual or '')==value,'digest or identity mismatch '+field)
                else:
                    require(abs(float(actual)-float(value))<=1e-12,'changed old score '+field)


def joined(raw,args,z):
    sample=dict(t=args['t'],x=z['history'][::40],axes=args['names'],tick=z['tick'],mit=z['mit'])
    return score.aligned(raw,sample)


def local(meta,z,raw,args,labels,windows,changes):
    steps=int(args['t'][0])+np.arange(len(z['history']))*STEP
    jt,it=raw['send_ns'],raw['raw_imu_send_ns']
    order=[list(raw['joint_names']).index(k) for k in args['names']]
    timing,candidate=setting(meta['arm'])
    reserve=5*MS if timing=='delay5' else 0
    count=0 if timing=='base' else int(timing[-1]) if timing.startswith('first') else len(labels)
    for i,(event,at) in enumerate(labels.items()):
        ordinal,trigger,due,now,apply,stamp=z['events'][i]
        require(ordinal==i+1 and due==trigger+WAIT and 0<=now-due<STEP and apply==int(i<count),'clock')
        before,after=z['readings'][i].reshape(2,3)
        observed=[None]*3
        if apply:
            ix=asof(it,due,reserve)
            require(stamp==it[ix] and due-stamp>=reserve and stamp<=at+WAIT,'causal sample')
            observed=raw['raw_imu'][ix,3:6]
            target=observed if candidate is None else rule.update(candidate,before,observed)
            np.testing.assert_array_equal(after,target)
        else:
            require(stamp==-1,'silent branch')
            np.testing.assert_array_equal(before,after)
        tag=dict(**meta,event=event)
        clock=dict(**tag,ordinal=ordinal,enabled=apply,board_switch_ns=at,trigger_ns=trigger,
                   trigger_delta_ms=(trigger-at)/MS,due_ns=due,applied_ns=now,reserve_ms=reserve/MS,
                   stamp_ns=stamp if apply else None,age_ms=(due-stamp)/MS if apply else None)
        for name,values in [('before',before),('measured',observed),('after',after)]:
            clock.update({name+'_'+axis:v for axis,v in zip('xyz',values)})
        changes.append(clock)
        bounds=np.array([steps[0],at,at+WAIT,at+400*MS])
        ix=span(it,steps[0],bounds[-1],10*MS)
        real=turns.angles(it[ix],raw['raw_imu'][ix,6:10],bounds)
        model=turns.angles(steps,z['history'][:,[4,5,6,3]],bounds)
        err=model-real
        use=(steps>=at)&(steps<at+400*MS)
        h=z['history'][use]
        j=jt.searchsorted(steps[use],'right')-1
        q=it.searchsorted(steps[use],'right')-1
        require(use.sum()==800 and max(steps[use]-it[q])<=10*MS and max(steps[use]-jt[j])<=4*MS,'window')
        pose=np.c_[h[:,10:22],h[:,38:42]]-raw['pose'][j][:,order]
        omega=h[:,7:10]-raw['raw_imu'][q,3:6]
        rms=prior.rms
        windows.append(dict(**tag,measured_deg=real[1:].sum(),predicted_deg=model[1:].sum(),
            signed_deg=err[1:].sum(),abs_deg=abs(err[1:].sum()),post300_abs_deg=abs(err[2]),
            first100_error_deg=err[1],entry_error_deg=err[0],cumulative_deg=err.sum(),
            gyro_rmse=rms(omega),gyro_z_rmse=rms(omega[:,2]),leg_rmse=rms(pose[:,:12]),
            wheel_rmse=rms(pose[:,12:]),right_rear_rmse=rms(pose[:,15])))


def gather(path,keys,arms):
    totals=[];axes=[];windows=[];changes=[]
    for k in keys:
        _,raw,args,labels=sim.archive(k)
        require(args['names'][15]=='RR_foot_joint','right rear index')
        for arm in arms:
            z=prior.records(path,k,arm)
            tag=dict(sequence=k,arm=arm)
            row=prior.whole(tag,z,raw,args,axes)
            local(tag,z,raw,args,labels,windows,changes)
            current=axes[-19:]
            require(len(current)==19 and len({r['axis'] for r in current})==19,'axes')
            for name,items in [('leg',current[:12]),('wheel',current[12:16]),('gyro',current[16:])]:
                worst=max(items,key=lambda v:v['rmse'])
                row['worst_'+name]=worst['rmse']
                row['worst_'+name+'_axis']=worst['axis']
            row['right_rear_rmse']=current[15]['rmse']
            totals.append(row)
    check_previous(totals,axes,windows)
    return totals,axes,windows,changes
