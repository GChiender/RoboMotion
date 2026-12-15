"""SR13 offline cross-grid replay of the two archived SR12 mid-policy MIT streams."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'traction'))
from servo_grid import tc, dyn, s, MS, require, UNIFIED, NATIVE, Grid, digest, manifest, write, table

from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse
import csv
from study import quaternion_at, euler
from turn_summary import brake

OUT=tc.SOURCE/'时步收敛与同指令复验/交叉指令'
PAIRS=('NN','NU','UN','UU')
DELAY=np.tile([4*MS,0,0,4_500_000],4)
THRESHOLDS=(.001,.01,.1,1.)


def assemble(t,order,pre_t,prefix,raw,t0):
    require(raw.shape==(len(t),16,6) and prefix.shape==(len(pre_t),16,6)
            and np.array_equal(np.sort(order),np.arange(16)),'invalid MIT schema')
    stamps=np.r_[pre_t,t]
    require(len(pre_t)>0 and len(t)>0 and pre_t[0]<=t0-DELAY.max()
            and pre_t[-1]<=t0<t[0] and np.all(np.diff(stamps)>0),'missing or invalid history')
    model=np.concatenate([prefix,raw[:,np.argsort(order)]])
    require(np.isfinite(model).all(),'nonfinite MIT')
    return stamps,model


def contrast(values):
    nn,nu,un,uu=(values[k] for k in PAIRS)
    return dict(diagonal=uu-nn,grid_N=nu-nn,grid_U=uu-un,
                mit_N=un-nn,mit_U=uu-nu,interaction=uu-un-nu+nn)


def first(t,x,threshold):
    require(len(t)==len(x) and np.isfinite(x).all() and np.all(np.diff(t)>0),'invalid series')
    k=np.flatnonzero(np.abs(x)>threshold)
    return int(t[k[0]]) if len(k) else None


def cutoff(tilt,projection):
    require(tilt.shape==projection.shape and np.isfinite([tilt,projection]).all(),'invalid posture')
    bad=np.flatnonzero((abs(tilt)>5.)|(projection<.1))
    return int(bad[0]) if len(bad) else len(tilt)


def common_indices(n,u):
    j=u.searchsorted(n)
    require(np.all(np.diff(n)>0) and np.all(np.diff(u)>0)
            and np.all(j<len(u)) and np.array_equal(u[j],n),'incompatible grids')
    return j


def fixed():
    require(tc.read(UNIFIED/'contract.json')==manifest(),'SR12 source drift')
    return dict(input_sha256={p.name:tc.sha(p/'index.json') for p in (NATIVE,UNIFIED)},
                code_sha256=tc.sha(Path(__file__)),cases=tc.CASES,delay_ns=DELAY.tolist(),
                pair_order=list(PAIRS),arm='mid',scope='aborted_C_development_only',
                physical_transfer=False,independent=False)


def feeds(c):
    name=c['name']
    old={}
    record={}
    for label,root in [('N',NATIVE),('U',UNIFIED)]:
        path=root/f'{name}-mid.npz'
        ix=tc.read(root/'index.json')['files']
        require(tc.sha(path)==ix[path.name] and tc.sha(path.with_suffix('.json'))==ix[path.stem+'.json'],
                'prior file drift')
        r=tc.read(path.with_suffix('.json'))
        require(tc.sha(path)==r['sha256'] and r['source_sha256']==c['meta']['native_sha256']
                and r['summary']['trial_status']=='aborted' and not r['independent']
                and not r['physical_transfer'],'prior identity mismatch')
        record[label]=r
        with np.load(path,allow_pickle=False) as data:
            old[label]=dict(data)
    n,u=old['N'],old['U']
    for key in ('real_yaw','real_tilt','real_q','real_wheel','imu_ns','state_ns','zero'):
        np.testing.assert_array_equal(n[key],u[key])
    require(record['N']['descriptor']['recipe']==s.recipe('mid'),'unexpected variant')
    np.testing.assert_array_equal(u['cmd_order'],c['order'])
    np.testing.assert_array_equal(n['applied'],n['raw'])
    a=c['anchor']
    before,prefix=s.history(c,4.5)
    ticks=c['ticks'][c['warm']:c['ticks'].searchsorted(c['end'],'right')]
    np.testing.assert_array_equal(n['ticks']+a,ticks)
    active={}
    for k,raw in [('N',n['applied']),('U',u['cmd'])]:
        stamps,active[k]=assemble(ticks,c['order'],before,prefix,raw,c['t0'])
    np.testing.assert_array_equal(stamps-a,u['stamps'])
    np.testing.assert_array_equal(active['U'],u['model_mit'])
    np.testing.assert_array_equal(u['on'],u['stamps'][:,None]+DELAY)
    np.testing.assert_array_equal(active['N'][:,:,2:],active['U'][:,:,2:])
    return old,record,stamps,active


def replay(c,bot,parameters,stamps,commands,grid):
    start,end=c['t0'],c['end']
    kwargs=(bot,start,end,c['initial'],stamps,commands,parameters)
    if grid=='N':
        sim=dyn.simulate(*kwargs)
    else:
        extra=stamps[(stamps>=c['switch'])&(stamps<=c['stand'])]+6*MS
        adapter=Grid(start,end,dyn.STEP_NS,extra)
        with patch.object(dyn,'np',adapter):
            sim=dyn.simulate(*kwargs)
        require(adapter.called==1,'missing integration boundaries')
    t=sim['t_ns']
    actual=sim['effective_command_index']
    expected=np.column_stack([np.searchsorted(stamps+lag,t,side='right')-1 for lag in DELAY])
    np.testing.assert_array_equal(actual,expected)
    require(expected.min()>=0,'lost command prehistory')
    return sim


def observed(c,sim,reference):
    t=sim['t_ns']-c['anchor']
    imu=reference['imu_ns']
    state=reference['state_ns']
    q=quaternion_at(t,sim['quat_xyzw'],imu)
    yaw,tilt,projection=euler(q)
    yaw-=yaw[0]
    leg=np.arange(16)%4!=3
    def sample(x):
        return np.stack([np.interp(state,t,y) for y in x.T],axis=1)
    return dict(yaw=yaw,tilt=tilt,projection=projection,gyro_z=np.interp(imu,t,sim['gyro'][:,2]),
                q=sample(sim['q'][:,leg]),wheel=sample(sim['dq'][:,~leg]))


def assemble_case(name):
    c=tc.load_case(name)
    card,bot=tc.plant()
    old,records,stamps,active=feeds(c)
    a=c['anchor']
    require(dyn.model_fingerprint(bot)==records['N']['descriptor']['base'],'model changed')
    parameters=deepcopy(card['effective_parameters'])
    for joint in s.WHEELS:
        parameters[joint]['delay_ms']=4.5
    np.testing.assert_array_equal(dyn.parameter_arrays(parameters)[0],DELAY)
    output=dict(imu_ns=old['N']['imu_ns'],state_ns=old['N']['state_ns'],
                real_yaw=old['N']['real_yaw'],real_tilt=old['N']['real_tilt'],
                stamps=stamps-a,cmd_N=active['N'],cmd_U=active['U'],
                switch=np.int64(c['switch']-a),zero=np.int64(c['bounds'][3]-a))
    for tag in PAIRS:
        source,grid=tag
        sim=replay(c,bot,parameters,stamps,active[source],grid)
        t=sim['t_ns']-a
        if grid=='N':
            if tag=='NN':
                output['native']=t
                require(len(t)==records['N']['solver_steps']+1,'wrong native grid')
            np.testing.assert_array_equal(t,output['native'])
            ids=slice(None)
        else:
            np.testing.assert_array_equal(t,old['U']['t'])
            np.testing.assert_array_equal(sim['effective_command_index'],old['U']['source'])
            output['unified']=t
            ids=common_indices(output['native'],t)
        v=observed(c,sim,old[source])
        if source==grid:
            metrics,curves=tc.compare(c['meta'],a,c['real'],sim)
            require(metrics['summary']==records[source]['metrics']['summary'],'score drift')
            for key,values in curves.items():
                np.testing.assert_array_equal(values,old[source][key])
            for key,values in v.items():
                if key!='projection':
                    np.testing.assert_array_equal(values,old[source]['sim_'+key])
            if tag=='NN':
                require(digest([sim[key] for key in ('t_ns','q','dq','quat_xyzw','gyro','tau')]+
                               [old[source][k] for k in ('raw','applied')])==records['N']['full_sha256'],
                        'native raw state drift')
        for key,x in v.items():
            output[tag+'_'+key]=x
        for key in ('quat_xyzw','gyro','dq','q'):
            output[tag+'_solver_'+key]=sim[key][ids]
        del sim
    return c,output


def analyse(c,v):
    turn=int(v['switch'])
    t=v['imu_ns']
    rel=t-turn
    knot=v['native']-turn
    extra=np.setdiff1d(v['unified'],v['native'])-turn
    require(extra[0]==6*MS,'unexpected first solver change')
    first_extra=int(extra[0])
    post=int(knot.searchsorted(first_extra,'right'))
    delta=abs(v['cmd_N']-v['cmd_U'])
    different=np.any(delta!=0,axis=(1,2))
    tick=int(np.flatnonzero(different)[0])
    first_mit=int(v['stamps'][tick]-turn)
    require(knot[post]<first_mit,'difference in MIT before the solver')
    first_effect=int(((v['stamps'][:,None]+DELAY-turn)[np.any(delta!=0,axis=2)]).min())
    require(first_effect>=first_mit,'invalid command order')
    states={}
    result={}
    valid=len(t)
    for tag in PAIRS:
        y=v[tag+'_yaw']
        p=v[tag+'_projection']
        tilt=v[tag+'_tilt']
        count=cutoff(tilt-v['real_tilt'],p)
        valid=min(valid,count)
        states[tag]=np.concatenate([v[tag+'_solver_'+key] for key in ('q','dq','quat_xyzw','gyro')],axis=1)
        raw_tail=float(np.median(y[t>=t[-1]-500*MS]))
        stable=brake(t,y,v[tag+'_gyro_z'],int(v['zero']),0.) if count==len(t) else None
        result[tag]=dict(case=c['name'],pair=tag,diagonal=tag[0]==tag[1],
                         max_tilt_deg=float(np.max(tilt)),first_invalid_ms=int(rel[count])/MS if count<len(t) else None,
                         last_valid_ms=int(rel[count-1])/MS if count else None,
                         first_tilt30_ms=next((int(x)/MS for x in rel[tilt>30]),None),
                         valid_samples=count,tail_still=stable['tail_still'] if stable else None,
                         valid_end_deg=raw_tail if stable and stable['tail_still'] else None)
    require(valid>0,'no common comparison window')
    for left,right,upto in [('NN','UU',post),('NN','NU',post),('UN','UU',post),
                             ('NN','UN',knot.searchsorted(first_effect,'right')),
                             ('NU','UU',knot.searchsorted(first_effect,'right'))]:
        np.testing.assert_array_equal(states[left][:upto],states[right][:upto])
    require(np.any(states['NN'][post]!=states['UU'][post]),'missing initial solver response')
    grid_yaws={}
    for tag in PAIRS:
        head,_,_=euler(v[tag+'_solver_quat_xyzw'])
        grid_yaws[tag]=head-head[0]
    phases=contrast({k:v[k+'_yaw'] for k in PAIRS})
    grid_phases=contrast(grid_yaws)
    rows=[]
    for label in phases:
        limit=len(t) if label=='diagonal' else valid
        final=int(knot.searchsorted(rel[limit-1],'right'))
        y=phases[label][:limit]
        row=dict(case=c['name'],effect=label,end_ms=int(rel[limit-1])/MS,
                 max_abs_deg=float(abs(y).max()),last_sample_deg=float(y[-1]))
        for d in THRESHOLDS:
            for clock,x,series in [('imu',rel[:limit],y),('solver',knot[:final],grid_phases[label][:final])]:
                stamp=first(x,series,d)
                row[f'{clock}_{d:g}deg_ms']=stamp/MS if stamp is not None else None
        rows.append(row)
    samples=[]
    landmarks=[(str(ms),ms*MS) for ms in (10,20,50,100,200,500,1000,1500,2000,3000,4000,5000,6000)]
    landmarks.extend([('common_end',int(rel[valid-1])),('zero',int(v['zero'])-turn)])
    for label,at in landmarks:
        if at<=rel[valid-1]:
            sample={k:float(np.interp(at,rel[:valid],v[k+'_yaw'][:valid])) for k in PAIRS}
            samples.append(dict(case=c['name'],moment=label,t_ms=at/MS,**sample,**contrast(sample)))
    terminal={k:result[k]['valid_end_deg'] for k in PAIRS}
    diag=terminal['UU']-terminal['NN'] if None not in (terminal['UU'],terminal['NN']) else None
    # A valid fixed-input terminal contribution requires both constituent tails.
    contributions={}
    for key,i,j in [('grid_N','NU','NN'),('grid_U','UU','UN'),('mit_N','UN','NN'),('mit_U','UU','NU')]:
        contributions[key]=terminal[i]-terminal[j] if None not in (terminal[i],terminal[j]) else None
    if None not in terminal.values():
        contributions=contrast(terminal)
    before=post-1
    summary=dict(case=c['name'],anchor_ns=int(c['anchor']),switch_ns=int(c['switch']),
                 zero_ms=(int(v['zero'])-turn)/MS,extra_nodes=len(extra),
                 last_same_solver_ms=int(knot[before])/MS,first_extra_ms=first_extra/MS,
                 first_solver_difference_ms=int(knot[post])/MS,
                 first_solver_dq_rad_s=float(abs(v['NN_solver_dq'][post]-v['UU_solver_dq'][post]).max()),
                 first_solver_q_rad=float(abs(v['NN_solver_q'][post]-v['UU_solver_q'][post]).max()),
                 first_distinct_mit_ms=first_mit/MS,first_distinct_effect_ms=first_effect/MS,
                 first_distinct_leg_target_rad=float(delta[tick,:,0].max()),
                 first_distinct_wheel_target_rad_s=float(delta[tick,:,1].max()),
                 mits_with_changes=int(different.sum()),total_policy_ticks=int((v['stamps']>c['t0']-c['anchor']).sum()),
                 common_last_valid_ms=int(rel[valid-1])/MS,diag_tail_gap_deg=diag,
                 diagonal_zero_gap_deg=float(np.interp(int(v['zero']),t,phases['diagonal'])))
    return dict(summary=summary,cells=list(result.values()),events=rows,snapshots=samples,
                contributions=contributions,trial='aborted',independent=False,physical_transfer=False)


def export(name):
    c,v=assemble_case(name)
    data=analyse(c,v)
    file=OUT/f'{name}.npz'
    np.savez(file,**v)
    data['sha256']=tc.sha(file)
    write(file.with_suffix('.json'),data)
    print(name,data['summary'],[(a['pair'],a['first_invalid_ms'],a['valid_end_deg']) for a in data['cells']],flush=True)
    return data


TABLES={'时序.csv':'summary','交叉结果.csv':'cells','放大时刻.csv':'events','前缀分解.csv':'snapshots'}


def collect(all_cases,field):
    return [r for case in all_cases for r in ([case[field]] if field=='summary' else case[field])]


def run():
    guard=fixed()
    OUT.mkdir(exist_ok=False)
    write(OUT/'contract.json',guard)
    with ProcessPoolExecutor(4) as pool:
        records=list(pool.map(export,tc.CASES))
    require(guard==fixed(),'inputs changed during replay')
    for f,k in TABLES.items():
        table(OUT/f,collect(records,k))
    write(OUT/'index.json',dict(files={f.name:tc.sha(f) for f in sorted(OUT.iterdir())},
                                independent=False,physical_transfer=False))


def check():
    require(fixed()==tc.read(OUT/'contract.json'),'archive mismatch')
    ix=tc.read(OUT/'index.json')
    require(not ix['independent'] and not ix['physical_transfer'] and len(ix['files'])==13,'bad archive scope')
    for fn,h in ix['files'].items():
        require(tc.sha(OUT/fn)==h,'archive hash mismatch')
    records=[]
    for name in tc.CASES:
        c=tc.load_case(name)
        old,_,stamps,commands=feeds(c)
        with np.load(OUT/f'{name}.npz',allow_pickle=False) as f:
            v=dict(f)
        r=tc.read(OUT/f'{name}.json')
        require(r['sha256']==tc.sha(OUT/f'{name}.npz'),'curve mismatch')
        np.testing.assert_array_equal(stamps-c['anchor'],v['stamps'])
        np.testing.assert_array_equal(v['unified'],old['U']['t'])
        for k in ('N','U'):
            np.testing.assert_array_equal(commands[k],v['cmd_'+k])
            for field in ['yaw','tilt','q','wheel','gyro_z']:
                np.testing.assert_array_equal(old[k]['sim_'+field],v[k+k+'_'+field])
        # Rebuild the regular and event nodes without the engine adapter.
        steps=np.arange(c['t0'],c['end'],dyn.STEP_NS,dtype=np.int64)
        for k in ('N','U'):
            frame_change=np.any(np.diff(commands[k],axis=0)!=0,axis=2)
            extra=(stamps[1:,None]+DELAY)[frame_change]
            expected=np.unique(np.r_[steps,extra[(extra>=c['t0'])&(extra<=c['end'])],c['end']])
            np.testing.assert_array_equal(expected-c['anchor'],v['native'])
        motion=stamps[(stamps>=c['switch'])&(stamps<=c['stand'])]
        np.testing.assert_array_equal(np.union1d(v['native'],motion+6*MS-c['anchor']),v['unified'])
        require(r==dict(analyse(c,v),sha256=r['sha256']),'metrics drift')
        for row in r['snapshots']:
            np.testing.assert_allclose(row['grid_N']+row['mit_U'],row['diagonal'],atol=1.e-12,rtol=0)
            np.testing.assert_allclose(row['grid_U']+row['mit_N'],row['diagonal'],atol=1.e-12,rtol=0)
        for tag in PAIRS:
            tilt=abs(v[tag+'_tilt']-v['real_tilt'])
            ok=np.logical_and.accumulate((tilt<=5)&(v[tag+'_projection']>=.1))
            cell=next(z for z in r['cells'] if z['pair']==tag)
            require(int(ok.sum())==cell['valid_samples'],'cutoff mismatch')
            if not ok.all():
                require(cell['valid_end_deg'] is None,'terminal invalidity ignored')
        records.append(r)
        print('CHECKED',name,r['summary']['diag_tail_gap_deg'])
    for file,key in TABLES.items():
        with (OUT/file).open(encoding='utf-8-sig') as f:
            entries=list(csv.DictReader(f))
        expected=[{k:str(x) if x is not None else '' for k,x in row.items()} for row in collect(records,key)]
        require(entries==expected,'table mismatch')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--run',action='store_true')
    flags.add_argument('--check',action='store_true')
    check() if parser.parse_args().check else run()
