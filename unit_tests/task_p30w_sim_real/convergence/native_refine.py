"""SR13. Time refinement of frozen real MIT inputs on the four old turns."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import csv
import argparse
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'policy'))
import turn_cases as tc
from turn_cases import MS, dyn, require
from experiment import enrich
from fit import sample
from turn_summary import trace_metrics, write

STEPS=(500000,250000,125000,62500)
DEST=tc.SOURCE/'时步收敛与同指令复验'/'实测MIT'


LATENCY=np.tile([4*MS,0,0,0],4)


def clock(t0,end,t,u,step):
    require(step in STEPS and np.issubdtype(t.dtype,np.integer) and len(t)>0
            and t[0]<=t0-4*MS and t0<end and np.all(np.diff(t)>0)
            and u.shape==(len(t),16,6) and np.isfinite(u).all(),'bad history, span or step')
    grid=np.arange(t0,end,step,dtype=np.int64)
    for latency in (0,4*MS):
        cols=u[:,LATENCY==latency]
        changed=np.flatnonzero(np.any(cols[:-1]!=cols[1:],axis=(1,2)))+1
        events=t[changed]+latency
        grid=np.union1d(grid,events[(events>=t0)&(events<=end)])
    return np.union1d(grid,np.array([end],dtype=np.int64))


def verify_clock(g,ids,t0,end,t,u,step):
    require(g.dtype==np.int64 and np.array_equal(g,clock(t0,end,t,u,step))
            and ids.shape==(len(g),16) and ids.min()>=0 and ids.max()<len(t),
            'incorrect grid or index range')
    for j,d in enumerate(LATENCY):
        i=ids[:,j]
        newer=i+1<len(t)
        require((t[i]+d<=g).all() and (t[i[newer]+1]+d>g[newer]).all(),'command not active')


def crossing(t,x,threshold):
    require(len(t)>0 and t.dtype==np.int64 and np.all(np.diff(t)>0) and t.shape==x.shape
            and np.isfinite(x).all() and np.isfinite(threshold),'invalid threshold trace')
    i=np.flatnonzero(x>threshold)
    if not len(i):
        return dict(status='right_censored',last_ok_ns=int(t[-1]),first_bad_ns=None)
    if i[0]==0:
        return dict(status='left_censored',last_ok_ns=None,first_bad_ns=int(t[0]))
    return dict(status='observed',last_ok_ns=int(t[i[0]-1]),first_bad_ns=int(t[i[0]]))


def common_stop(events):
    require(len(events)==len(STEPS),'not all refinements present')
    ends=[r['last_ok_ns'] for r in events]
    return None if None in ends else min(ends)


def match_archive(scores,v,record,prior):
    require(scores==record['metrics'] and set(prior)==set(v),'different metrics or fields')
    for key in prior:
        require(np.array_equal(v[key],prior[key]),f'changed archived curve {key}')
    return len(prior)


def source(name):
    c=tc.load_case(name)
    meta,w=tc.native(tc.SOURCE,name)
    proof,inp=tc.observe(w,meta,c['anchor'],0)
    require(inp is not None and not proof['issues'],'input audit failed')
    h=tc.history(w,inp)
    r=c['reference']
    require(h[0]==c['t0'] and h[1]==c['end'] and tc._digest(inp)==r['window']['command_sha256']
            and tc._digest(h)==r['history_sha256'] and r['status']=='aborted','identity mismatch')
    for key,x in c['initial'].items():
        np.testing.assert_array_equal(x,h[2][key])
    return c,h


def check_previous(name,step,fp,c,metrics,v):
    tag={500000:'ref_j',250000:'ref_j_half'}[step]
    path=tc.ARCHIVE/'curves'/f'{name}-{tag}.json'
    require(tc.sha(path)==tc.read(tc.ARCHIVE/'index.json')['table'][name][tag],'SR9 digest mismatch')
    ref=tc.read(path)
    path=path.with_suffix('.npz')
    require(ref['step_ns']==step and ref['fingerprint']==fp and ref['status']=='aborted'
            and ref['history_sha256']==c['reference']['history_sha256']
            and ref['sha256']==tc.sha(path),'different SR9 conditions')
    with np.load(path,allow_pickle=False) as prev:
        return match_archive(metrics,v,ref,dict(prev))


def thresholds(v):
    t=v['imu_ns']
    tt=np.r_[v['pre_ns'][v['pre_ns']<0],t]
    tilt=np.abs(v['sim_tilt']-v['real_tilt'])
    pre=np.abs(v['sim_pre']-v['real_pre'])
    return dict(tilt5=crossing(tt,np.r_[pre[v['pre_ns']<0],tilt],5.),
                gravity5=crossing(t,v['gravity_error_deg'],5.),
                yaw1=crossing(t,np.abs(v['sim_yaw']-v['real_yaw']),1.),
                body30=crossing(t,v['sim_tilt'],30.),
                body60=crossing(t,v['sim_tilt'],60.))


def replay(args):
    name,step,folder=args
    c,h=source(name)
    card,bot=tc.plant()
    p=card['effective_parameters']
    np.testing.assert_array_equal(dyn.parameter_arrays(p)[0],LATENCY)
    a=c['anchor']
    r=dict(name=name,step_ns=step,status='aborted',source_sha256=c['meta']['native_sha256'],
           history_sha256=tc._digest(h),anchor_ns=int(a),init_ns=int(h[0]),end_ns=int(h[1]),
           switch_ns=int(c['switch']-a),zero_ns=int(c['bounds'][3]-a),matched_arrays=0,
           physical_transfer=False,independent=False)
    path=folder/f'{name}-{step}.json'
    try:
        with patch.object(dyn,'STEP_NS',step):
            r['fingerprint']=dyn.model_fingerprint(bot)
            sim=dyn.simulate(bot,*h[:5],parameters=p)
        g=sim['t_ns']
        verify_clock(g,sim['effective_command_index'],h[0],h[1],h[3],h[4],step)
        r['grid_sha256']=hashlib.sha256(g.tobytes()).hexdigest()
        r['solver_steps']=len(g)-1
        r['event_count']=int(np.count_nonzero(sim['command_change']))
        metrics,v=tc.compare(c['meta'],a,c['real'],sim)
    except (RuntimeError,ValueError) as exc:
        if isinstance(exc,ValueError) and str(exc)!='yaw singularity':
            raise
        r['invalid']=str(exc)
        write(path,r)
        print(name,step,r['invalid'],flush=True)
        return r
    real=c['real']
    enrich(v,a,real,sim)
    v={k:x for k,x in v.items() if '_geometry_' not in k}
    mask=real['tj']>=a
    hips=list(range(0,16,4))
    for field in ('dq','tau'):
        v['real_hip_'+field]=real[field][mask][:,hips]
        v['sim_hip_'+field]=sample(sim,real['tj'][mask],field,hips)
        v['real_fl_'+field]=real[field][mask,2]
        v['sim_fl_'+field]=sample(sim,real['tj'][mask],field,[2])[:,0]
    if step in STEPS[:2]:
        r['matched_arrays']=check_previous(name,step,r['fingerprint'],c,metrics,v)
    v.update(t_ns=h[3]-a,mit=h[4])
    r.update(metrics=metrics,events=thresholds(v),brake=trace_metrics(c,v))
    curve=path.with_suffix('.npz')
    np.savez_compressed(curve,**v)
    r['curve_sha256']=tc.sha(curve)
    write(path,r)
    print(name,step,'archive_arrays',r['matched_arrays'],'cross_from_switch_ms',
          relative(r,'tilt5'),'signed_end_deg',metrics['summary']['error_deg'],flush=True)
    return r


def relative(r,key,edge='first_bad_ns'):
    stamp=r['events'][key][edge]
    return None if stamp is None else (stamp-r['switch_ns'])/MS


def contract():
    card,_=tc.plant()
    return dict(card=card,steps=list(STEPS),source_sha256=tc.sha(Path(__file__)),
                sr9_sha256=tc.sha(tc.ARCHIVE/'index.json'),cases=tc.CASES,
                scripts={x.name:tc.sha(x) for x in (Path(tc.__file__),Path(dyn.__file__),
                          HERE.parent/'policy/turn_summary.py',HERE.parent/'study.py',
                          HERE.parent/'hip/fit.py',HERE.parent/'cycles/replay_cycles.py')},
                physical_transfer=False,independent=False)


def produce(folder):
    freeze=contract()
    folder.mkdir(exist_ok=False)
    write(folder/'contract.json',freeze)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for step in STEPS:
            rows=list(pool.map(replay,[(n,step,folder) for n in tc.CASES]))
            if step in STEPS[:2]:
                require(all(r['matched_arrays'] for r in rows),'SR9 matching failed')
    require(contract()==freeze,'inputs changed')
    return rows


def distances(v,w,begin,stop):
    """Compare *matching* sample grids. w=None selects the real observations."""
    real=w is None
    if real:
        w=v
    for key in ('imu_ns','state_ns'):
        require(np.array_equal(v[key],w[key]),'different paired times')
    im=(v['imu_ns']>=begin)&(v['imu_ns']<=stop)
    st=(v['state_ns']>=begin)&(v['state_ns']<=stop)
    require(im.any() and st.any(),'empty segment')
    row=dict(imu=int(im.sum()),state=int(st.sum()))
    for key,label,mask in [('yaw','yaw_deg',im),('tilt','tilt_deg',im),('gyro_z','gyro_rad_s',im),
                           ('q','leg_rad',st),('wheel','wheel_rad_s',st)]:
        delta=v['sim_'+key][mask]-w[('real_' if real else 'sim_')+key][mask]
        row[label]=float(np.sqrt(np.mean(delta**2)))
        row['max_'+label]=float(np.max(abs(delta)))
    return row


def table(folder,name,rows,check):
    path=folder/name
    if check:
        with path.open(encoding='utf-8-sig') as f:
            require(list(csv.DictReader(f))==[{k:str(x) if x is not None else '' for k,x in row.items()}
                   for row in rows],'table mismatch '+name)
    else:
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def comparison(folder,check):
    curves=[]
    phases=[]
    changes=[]
    invalid=[]
    for name in tc.CASES:
        c,h=source(name)
        rows=[tc.read(folder/f'{name}-{s}.json') for s in STEPS]
        values=[]
        for r,step in zip(rows,STEPS):
            require(r['name']==name and r['step_ns']==step and r['history_sha256']==tc._digest(h)
                    and r['status']=='aborted','bad trial')
            if 'invalid' in r:
                invalid.append((name,step,r['invalid']))
                continue
            path=folder/f'{name}-{step}.npz'
            require(tc.sha(path)==r['curve_sha256'],'trace changed')
            with np.load(path,allow_pickle=False) as f:
                v=dict(f)
            values.append(v)
            require(np.array_equal(v['t_ns']+c['anchor'],h[3]) and np.array_equal(v['mit'],h[4]),
                    'stored real MIT mismatch')
            require(thresholds(v)==r['events'],'threshold mismatch')
            stats=r['metrics']['summary']
            curves.append(dict(case=name,step_ns=step,n_steps=r['solver_steps'],changes=r['event_count'],
                archive_arrays=r['matched_arrays'],status=r['status'],tilt5_last_ok_ms=relative(r,'tilt5','last_ok_ns'),
                tilt5_first_bad_ms=relative(r,'tilt5'),gravity5_ms=relative(r,'gravity5'),yaw1_ms=relative(r,'yaw1'),
                tilt30_ms=relative(r,'body30'),tilt60_ms=relative(r,'body60'),
                tail_tilt_deg=float(np.median(v['sim_tilt'][v['imu_ns']>=v['imu_ns'][-1]-500*MS])),
                tail_still_yaw_only=r['brake']['sim']['tail_still'],
                **{k:z if k!='screen_failures' else '|'.join(z) for k,z in stats.items()}))
        if len(values)!=len(STEPS):
            continue
        sw=rows[0]['switch_ns']
        stop=common_stop([r['events']['tilt5'] for r in rows])
        segments=[('all',0,int(c['end']-c['anchor']))]
        if stop is not None and stop>sw:
            segments.append(('prefix',sw,stop))
            if stop>=sw+1000*MS:
                segments.append(('first_1s',sw,sw+1000*MS))
        for phase,lo,hi in segments:
            for i,(step,v) in enumerate(zip(STEPS,values)):
                a=dict(case=name,phase=phase,start_ns=lo,stop_ns=hi,step_ns=step)
                phases.append(dict(**a,**distances(v,None,lo,hi)))
                if i==0:
                    continue
                x,y=rows[i-1],rows[i]
                ae,be=relative(x,'tilt5'),relative(y,'tilt5')
                changes.append(dict(**a,from_step_ns=STEPS[i-1],**distances(v,values[i-1],lo,hi),
                    delta_end_deg=y['metrics']['summary']['sim_end_deg']-x['metrics']['summary']['sim_end_deg'],
                    delta_crossing_ms=None if ae is None or be is None else be-ae))
    for filename,data in [('逐时步误差.csv',curves),('共同窗口实测误差.csv',phases),('相邻时步差.csv',changes)]:
        if data:
            table(folder,filename,data,check)
    return invalid


def perform(folder,check):
    if not check:
        produce(folder)
        bad=comparison(folder,False)
        write(folder/'index.json',dict(files={p.name:tc.sha(p) for p in sorted(folder.iterdir())},
                                       invalid=bad,independent=False,physical_transfer=False))
    index=tc.read(folder/'index.json')
    require(not index['physical_transfer'] and not index['independent'],'release flags')
    for key,value in index['files'].items():
        require(tc.sha(folder/key)==value,'checksum '+key)
    require(contract()==tc.read(folder/'contract.json'),'manifest drift')
    require(json.loads(json.dumps(comparison(folder,True)))==index['invalid'],'invalid count')
    require(not index['invalid'],'incomplete result')
    print('verified 4 turns x 4 steps',tc.sha(folder/'index.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=DEST)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate',action='store_true')
    mode.add_argument('--check',action='store_true')
    args=parser.parse_args()
    perform(args.folder,args.check)
