"""Cross-check saved arrays without control code and normalize left/right, front/rear residuals."""
import csv, json, hashlib, sys
from pathlib import Path
import numpy as np


def normalized(real,pred):
    rms=lambda x:float(np.linalg.norm(x)/np.sqrt(x.size))
    e,r,c=rms(pred-real),rms(real),rms(real-real.mean(axis=0))
    if min(r,c)<=0:
        raise ValueError('no reference variance')
    return dict(rmse=e,actual_rms=r,centered_rms=c,relative=e/r,relative_centered=e/c)


def run(raw_path,base,db,dest):
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    rows=lambda file:list(csv.DictReader((db/(file+'.csv')).open(encoding='utf-8-sig')))
    scores=json.loads((db/'physical.json').read_text())
    assert scores['freeze']==sha(db/'freeze.json')
    plan=json.loads((db/'freeze.json').read_text())
    assert plan['inputs'][raw_path.name]==sha(raw_path)
    actual=dict(np.load(raw_path))
    ax={(r['group'],r['method'],r['stage'],r['axis']):float(r['rmse']) for r in rows('axes')}
    keys={(r['group'],r['method'],r['stage']):r for r in rows('stages')}
    assert len(ax)==9792 and len(keys)==612
    stats=[]
    for group in (1,2):
        z=dict(np.load(db/f'pair{group}.npz'))
        with np.load(base/'时序'/f'g{group}_4_10_-1.npz') as src, np.load(db/f'g{group}_m00.npz') as dst:
            for k in src:
                assert np.array_equal(src[k],dst[k])
        e=actual['turn_command_board_ns'][2*group-2:2*group]
        times=z['t_ns']
        assert (np.diff(times)>0).all()
        sel=actual['target_board_ns'].searchsorted(times)
        assert np.array_equal(actual['target_board_ns'][sel],times)
        order=[list(actual['joint_names']).index(k) for k in z['axis_names']]
        target=actual['target'][sel][:,order,:6]
        assert np.array_equal(target,z['actual'])
        phases={'all':times>=e[0,0]}
        for side,(start,stop) in zip(('L','R'),e):
            k=(times>=start+2_000_000_000)&(times<stop-1_000_000_000)
            phases[side+'_steady']=k
            for label,idx in [('left',[12,14]),('right',[13,15]),('front',[12,13]),('rear',[14,15])]:
                for name in ('slot_m00','slot_hold','prior_hold'):
                    r=normalized(target[k][:,idx,1],z[name][k][:,idx,1])
                    np.testing.assert_allclose(r['rmse'],float(keys[(str(group),name,side+'_steady')][label]))
                    stats.append(dict(group=group,turn=side,section=label,case=name,n=sum(k),**r))
        for g,method,stage in keys:
            if g!=str(group):
                continue
            use=phases[stage] if stage in phases else z['stage']==stage
            delta=abs(z[method][use]-target[use])
            assert np.isfinite(delta).all()
            ok=(delta<=np.array([1.e-6,1.e-5,1.e-8,1.e-8,1.e-8,1.e-8])).all(axis=(1,2))
            a=(delta[:,:12,0]<=1e-6).all(1)&(delta[:,12:,1]<=1e-5).all(1)
            fields=keys[(g,method,stage)]
            assert len(a)==int(fields['n']) and sum(a)==int(fields['active_hits']) and sum(ok)==int(fields['packet_hits'])
            for j,n in enumerate(z['axis_names']):
                rm=float(np.linalg.norm(delta[:,j,int(j>=12)])/np.sqrt(len(a)))
                assert abs(rm-ax.pop((g,method,stage,n)))<1e-10
        for row in [r for r in scores['scores'] if r['group']==group]:
            filename=db/row['source']
            assert sha(filename)==row['sha256']
            q=dict(np.load(filename))
            si=q['sensor_tick']
            assert np.array_equal(q['tick_ns'][q['fired']]-q['board'][0],si[:,0]*500000)
            assert ((si[1:,0,None]-si[1:,1:])==[4,10]).all()
            stamps=q['tick_ns']
            prior=stamps.searchsorted(times)-1
            nominal=np.abs(stamps[:,None]-times).argmin(0)
            assert np.max(abs(stamps[nominal]-times))<250000
            for indices,label in ((prior,'prior_'),(nominal,'slot_')):
                assert np.array_equal(q['sim_mit'][indices],z[label+row['variant']])
    assert not ax and len(rows('pulse'))==504
    with dest.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)
    print('passed',len(keys),'stages, 9792 axes, 10 schedules + 2 old baseline traces and 504 pulse records')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
