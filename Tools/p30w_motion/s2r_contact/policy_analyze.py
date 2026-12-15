"""Reconstruct previous archives then write new paired diagnostics from immutable integrations."""
import json
from pathlib import Path
import sys
import numpy as np
from .policy import (prior,score,stages,seed,corrections,MS,sha,write,require,export,
                     matches,changepoints,TIMING)
from .policy_forecast import conditional, measured, arrivals
from .policy_parts import swap, timing, one_packet, align
from .policy_closed import VARIANTS
from s2r_transfer.timed import load_raw
from s2r_cycle.policy_phase import phase


def split(t,e):
    phase_id=stages(t,e)
    info=dict(all=t>=e[0,0])
    for name,(a,b) in zip(('L','R'),e):
        info[name+'_steady']=(t>=a+2000*MS)&(t<b-1000*MS)
    for label in dict.fromkeys(phase_id):
        if label!='warm':
            info[str(label)]=(phase_id==label)
    require(all(m.any() for m in info.values()),'short stage')
    return info


def score_methods(out,c,names,actual,methods,windows,group):
    for method,mit in methods.items():
        delta=mit-actual
        for name,mask in windows.items():
            key=dict(group=group,method=method,stage=name)
            metrics=score(delta[mask])
            out['stages'].append(dict(**key,**metrics))
            per_axis=np.sqrt(np.mean(prior.active(delta[mask])**2,axis=0))
            for i,axis in enumerate(names):
                out['axes'].append(dict(**key,axis=str(axis),rmse=per_axis[i],
                                   unit='rad/s' if i>=12 else 'rad',n=int(mask.sum())))
        bad=np.where(windows['all']&~matches(delta))[0]
        for k in np.split(bad,np.where(np.diff(bad)>1)[0]+1):
            if len(k):
                out['bursts'].append(dict(group=group,method=method,
                    first=int(k[0]),last=int(k[-1]),start_ms=(c['t'][k[0]]-c['start'])/MS,
                    last_ms=(c['t'][k[-1]]-c['start'])/MS,**score(delta[k])))


def spectrum(out,old,methods,group):
    for side,sign in (('L',1),('R',-1)):
        k=old['valid']&old['full']&(old['filtered_yaw']*sign>0.)
        t=old['t_ns'][k]
        elapsed=(t-t[0])/1e9
        for method in ('teacher','corrected','recurrent','slot_m00','slot_guard','slot_sync','slot_hold','slot_unbounded'):
            for j in range(12,16):
                r=phase(elapsed,old['actual'][k,j,1],methods[method][k,j,1])
                out['frequencies'].append(dict(group=group,side=side,method=method,
                                               joint=str(old['axis_names'][j]),n=len(t),**r))


def run(path,archive,base,out):
    if out!=base:
        out.mkdir()
    raw=load_raw(path)
    contract=json.loads((base/'freeze.json').read_text())
    evidence=json.loads((base/'physical.json').read_text())
    require(evidence['freeze']==sha(base/'freeze.json'),'changed planning')
    checks={r['source']:r['sha256'] for r in evidence['scores']}
    lag=contract['guard_us']
    oldmeta=json.loads((archive/'scores.json').read_text())
    oldplan=json.loads((archive/'frozen.json').read_text())
    require(sha(path)==oldplan['source']['sha256'] and oldplan['source']['models']==prior.HASHES and
            oldplan['selected']==TIMING,'changed prior')
    tables={k:[] for k in ['stages','axes','bursts','clock','spectral_parts','frequencies','stand','local']}
    parts=tables.pop('spectral_parts')
    for g,splitname in enumerate(('first','second'),1):
        p=archive/f'{splitname}.npz'
        require(sha(p)==oldmeta['pairs'][splitname]['sha256'],'archive mismatch')
        old=dict(np.load(p))
        c=prior.clip(raw,g-1)
        t=c['t']
        names=raw['joint_names'][c['order']]
        windows=split(t,raw['turn_command_board_ns'][2*g-2:2*g])
        for k,v in [('valid',windows['all']),('actual',c['actual']),('axis_names',names),
                    ('mode_walk',c['walk']),('t_ns',t)]:
            np.testing.assert_array_equal(old[k],v)
        mit,*_=prior.infer(raw,c,TIMING)
        np.testing.assert_array_equal(mit,old['teacher'])
        methods=dict(teacher=mit,ff_only=corrections(raw,c,mit),prior_recursive=old['recurrent'])
        extra={}
        for method,mode,delta in [('gate_only','yaw',lag),('history_only','sync',0),
                                 ('independent','independent',lag),('corrected','sync',lag)]:
            methods[method],extra[method+'_se2']=conditional(raw,c,mode,delta)
        methods['recurrent']=conditional(raw,c,'sync',lag,'recurrent')[0]
        if g==1:
            tables['local']=one_packet(raw,c,lag)
        q=measured(raw,c).q[:,12:]
        for start in np.split(np.where(~c['walk'])[0],np.where(np.diff(np.where(~c['walk'])[0])>1)[0]+1):
            if not len(start):
                continue
            for j in range(4):
                k=start[t[start]>=c['start']]
                ff=c['actual'][k,12+j,2]
                tables['stand'].append(dict(group=g,axis=names[12+j],first=int(k[0]),n=len(k),
                   entry_source='earlier MIT and position' if start[0]==0 else 'switch position',
                   anchor=seed(raw,c)[j] if start[0]==0 else q[k[0],j],
                   span_sum=np.ptp(ff+q[k,j]),nonzero=int((ff!=0).sum()),max_abs_nm=max(abs(ff)),
                   clipped=int((abs(q[k,j])>=12.499).sum())))
        for case in VARIANTS:
            file=base/f'g{g}_{case}.npz'
            require(sha(file)==checks[file.name],'changed simulation')
            sim=dict(np.load(file))
            clock=timing(dict(group=g,case=case),c,sim)
            clock.update(zip(('L_start_ms','L_end_ms','R_start_ms','R_end_ms'),
                          (changepoints(sim['tick_ns'],sim['walk'])-changepoints(t,c['walk']))/MS))
            tables['clock'].append(clock)
            k=arrivals(sim['tick_ns'],t)
            j=align(sim['tick_ns'],t)
            methods['prior_'+case]=sim['sim_mit'][k]
            methods['slot_'+case]=sim['sim_mit'][j]
            if case=='hold':
                extra['held_tick']=sim['tick_ns'][j]
                extra['factorial_active'],rows=swap(raw,c,sim,windows,g)
                parts.extend(rows)
        score_methods(tables,c,names,c['actual'],methods,windows,g)
        spectrum(tables,old,methods,g)
        with (out/f'pair{g}.npz').open('xb') as f:
            np.savez_compressed(f,**extra,**methods,axis_names=names,t_ns=t,valid=windows['all'],
                                mode_walk=c['walk'],steps=c['steps'],actual=c['actual'],q_wheels=q,
                                stage=stages(t,raw['turn_command_board_ns'][2*g-2:2*g]))
        for k in ('teacher','corrected','recurrent','slot_m00','slot_hold'):
            print(g,k,score((methods[k]-c['actual'])[windows['all']]),flush=True)
    tables['parts']=parts
    for key,data in tables.items():
        export(out/(key+'.csv'),data)
    write(out/'audit.json',dict(archive={k:sha(archive/k) for k in
           ('first.npz','second.npz','scores.json','frozen.json')},
           rows={k:len(v) for k,v in tables.items()},simulation=sha(base/'physical.json'),
           freeze=sha(base/'freeze.json')))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
