"""SR13 initial contact. Reuse recorded SR12 policy outputs in fixed MIT replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv

import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'traction'))
from servo_grid import NATIVE, UNIFIED, Grid, manifest, require, tc, dyn, MS, s, digest, table, write

MJ=dyn.mj
OUT=tc.SOURCE/'时步收敛与同指令复验'/'初始接触'
VARIANTS={'base500':('base',UNIFIED,500000), 'base125':('base',UNIFIED,125000),
          'midCommon':('mid',UNIFIED,500000), 'midNative':('mid',NATIVE,500000)}
ORDER=['FL','RL','FR','RR']


def clearance(z,axis,sizes):
    """Lowest material point of a finite cylinder above the flat plane."""
    return np.asarray(z)-sizes[:,0]*np.linalg.norm(axis[:,:2],axis=1)-sizes[:,1]*abs(axis[:,2])


def first(t,active,width):
    """First left edge of a sustained interval, milliseconds from t0."""
    require(t[0]==0 and len(active)==len(t)-1 and width>=0 and np.all(np.diff(t)>0),'bad interval')
    cuts=np.diff(np.r_[0,active.astype(int),0])
    left,right=np.flatnonzero(cuts==1),np.flatnonzero(cuts==-1)
    valid=left[t[right]-t[left]>=width*MS]
    return float(t[valid[0]]/MS) if valid.size else None


def settled(t,loads,v):
    return first(t,(loads>1.).all(axis=1)&(abs(v)<=.01),100)


def average(t,x,lo,hi):
    require(t[0]<=lo<hi<=t[-1] and np.all(np.diff(t)>0) and len(t)==len(x)+1,'bad phase')
    w=np.maximum(0,np.minimum(hi,t[1:])-np.maximum(lo,t[:-1]))
    return np.average(x,weights=w,axis=0)

def first_diff(t,u,v):
    require(len(t)==len(u) and u.shape==v.shape and np.all(np.diff(t)>0),'different domains')
    i=np.flatnonzero((u!=v).reshape(len(t),-1).any(axis=1))
    return int(t[i[0]]) if len(i) else None


def archived(c,variant):
    tag,root,_=VARIANTS[variant]
    file=root/(c['name']+'-'+tag+'.npz')
    rec=file.with_suffix('.json')
    ix=tc.read(root/'index.json')
    for path in (file,rec):
        require(tc.sha(path)==ix['files'][path.name],'SR12 file drift')
    meta=tc.read(rec)
    require(meta['summary']['trial_status']=='aborted' and meta['sha256']==ix['files'][file.name]
            and meta['source_sha256']==c['meta']['native_sha256'] and not meta['independent']
            and not meta['physical_transfer'],'invalid reference')
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


def commands(c,variant,v):
    tag,root,_=VARIANTS[variant]
    lag=s.recipe(tag)['lag_ms']
    pre,cmd=s.history(c,lag)
    if root==NATIVE:
        np.testing.assert_array_equal(v['applied'],v['raw'])
        stamps=np.r_[pre,v['ticks']+c['anchor']]
        frames=np.concatenate([cmd,v['applied'][:,np.argsort(c['order'])]])
    else:
        np.testing.assert_array_equal(c['order'],v['cmd_order'])
        np.testing.assert_array_equal(v['model_mit'][len(pre):,c['order']],v['cmd'])
        stamps=v['stamps']+c['anchor']
        frames=v['model_mit']
    np.testing.assert_array_equal(stamps[:len(pre)],pre)
    np.testing.assert_array_equal(frames[:len(pre)],cmd)
    np.testing.assert_array_equal(stamps[len(pre):],c['ticks'][c['warm']:c['warm']+len(stamps)-len(pre)])
    return stamps,frames


class Observe:
    """One private replay per worker. Euler contact data are at the step's left endpoint."""
    def __init__(self,m):
        self.wheel=[m.geom(g).id for g in s.GEOMS]
        self.slots={j:i for i,j in enumerate(self.wheel)}
        self.floor=m.geom('floor').id
        require(m.opt.integrator==MJ.mjtIntegrator.mjINT_EULER
                and m.geom_type[self.floor]==MJ.mjtGeom.mjGEOM_PLANE
                and (m.geom_type[self.wheel]==MJ.mjtGeom.mjGEOM_CYLINDER).all()
                and m.geom_pos[self.floor,2]==0 and np.array_equal(m.geom_quat[self.floor],[1,0,0,0]),
                'geometry or integration method changed')
        self.sizes=m.geom_size[self.wheel,:2]
        self.rows=[]
        self.wrench=np.zeros(6)

    def __getattr__(self,key):
        return getattr(MJ,key)

    def mj_step(self,m,d):
        before=d.time
        vz=d.qvel[2]
        MJ.mj_step(m,d)
        normal=np.zeros(4)
        for j,contact in enumerate(d.contact):
            g,h=contact.geom
            if g!=self.floor and h!=self.floor:
                continue
            wheel=h if g==self.floor else g
            require(wheel in self.slots and abs(contact.frame[2])>1.-1.e-12,'unknown contact pair')
            MJ.mj_contactForce(m,d,j,self.wrench)
            normal[self.slots[wheel]]+=self.wrench[0]
        gap=clearance(d.geom_xpos[self.wheel,2],d.geom_xmat[self.wheel,6:9],self.sizes)
        self.rows.append((before,vz,d.qfrc_constraint[2],*normal,*(1000*gap)))


def replay(c,card,bot,variant,length):
    tag,root,step=VARIANTS[variant]
    v=archived(c,variant)
    start=c['t0']
    end=start+length
    require(start<end<c['end'] and length%500000==0,'bad horizon')
    params={name:dict(z) for name,z in card['effective_parameters'].items()}
    for name in s.WHEELS:
        params[name]['delay_ms']=s.recipe(tag)['lag_ms']
    times,cmd=commands(c,variant,v)
    keep=times<end
    times,cmd=times[keep],cmd[keep]
    # Refinements keep t0 and every SR12 event, including the unused comparison events.
    base=np.arange(start,end,step,dtype=np.int64)
    if root==UNIFIED:
        base=np.union1d(base,v['t']+c['anchor'])
    grid=Grid(start,end,dyn.STEP_NS,base)
    observer=Observe(bot.model)
    with patch.object(dyn,'np',grid),patch.object(dyn,'mj',observer):
        sim=dyn.simulate(bot,start,end,c['initial'],times,cmd,params)
    t=sim['t_ns']-start
    z=np.array(observer.rows)
    require(grid.called==1 and len(z)==len(t)-1 and np.diff(t).max()<=step,'wrong grid')
    np.testing.assert_allclose(z[:,0],t[:-1]*1.e-9,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(z[:,2],z[:,3:7].sum(1),atol=1.e-8,rtol=0)
    if root==UNIFIED:
        np.testing.assert_array_equal(t,np.union1d(base[base<=end]-start,[length]))
    return dict(t=t,vz_m_s=z[:,1],constraint_N=z[:,2],load_N=z[:,3:7],gap_mm=z[:,7:],
                q=sim['q'],dq=sim['dq'],xyz=sim['base_xyz'],quat=sim['quat_xyzw'],
                gyro=sim['gyro'],cmd=cmd,stamp=times-start)

def verify(c,variant,z):
    from study import quaternion_at,euler
    t=z['t']
    np.testing.assert_allclose(z['constraint_N'],z['load_N'].sum(1),rtol=0,atol=1.e-8)
    require((z['load_N']>=-1.e-8).all() and abs(z['gap_mm'][0].min())<1.e-8,
            'bad initial placement or load')
    np.testing.assert_array_equal(z['q'][0],c['initial']['q'])
    np.testing.assert_array_equal(z['dq'][0],c['initial']['dq'])
    np.testing.assert_array_equal(z['xyz'][0,:2],[0.,0.])
    np.testing.assert_allclose(z['quat'][0],c['initial']['imu'][6:10]/
                               np.linalg.norm(c['initial']['imu'][6:10]),atol=1.e-12,rtol=0)
    v=archived(c,variant)
    times,cmd=commands(c,variant,v)
    active=times<c['t0']+t[-1]
    np.testing.assert_array_equal(z['cmd'],cmd[active])
    np.testing.assert_array_equal(z['stamp'],times[active]-c['t0'])
    relative=t-(c['anchor']-c['t0'])
    if VARIANTS[variant][1]==UNIFIED:
        base=v['t'][(v['t']>=relative[0])&(v['t']<=relative[-1])]
        fine=np.arange(0,t[-1],VARIANTS[variant][2],dtype=np.int64)+relative[0]
        np.testing.assert_array_equal(relative,np.union1d(base,fine))
    if variant!='base125':
        # The native contact archive sampled every 5 ms. Compare it directly.
        if variant=='midNative':
            ok=v['contact_ns']<relative[-1]
            j=relative.searchsorted(v['contact_ns'][ok])
            np.testing.assert_array_equal(relative[j],v['contact_ns'][ok])
            np.testing.assert_array_equal(z['load_N'][j],v['forces'][ok,2:6])
        leg=np.arange(16)%4!=3
        for clock,key,data in [('state_ns','sim_q',z['q'][:,leg]),
                               ('state_ns','sim_wheel',z['dq'][:,~leg]),
                               ('imu_ns','sim_gyro_z',z['gyro'][:,2,None])]:
            valid=v[clock]<=relative[-1]
            x=np.stack([np.interp(v[clock][valid],relative,col) for col in data.T],axis=1)
            np.testing.assert_array_equal(x[:,0] if x.shape[1]==1 else x,v[key][valid])
        for clock,key in [('pre_ns','sim_pre'),('imu_ns','sim_tilt')]:
            valid=v[clock]<=relative[-1]
            if valid.any():
                q=quaternion_at(relative,z['quat'],v[clock][valid])
                np.testing.assert_array_equal(euler(q)[1],v[key][valid])


def metrics(c,variant,z):
    t,load=z['t'],z['load_N']
    start=c['bounds'][0]-c['t0']
    switch=c['switch']-c['t0']
    live=load>1.
    static=slice(int(t.searchsorted(start-500*MS)),int(t.searchsorted(start)))
    initial=z['xyz'][0,2]
    def peaks(stop):
        return load[t[:-1]<stop].max(axis=0).tolist()
    info=dict(initial_z_m=float(initial),initial_gap_mm=z['gap_mm'][0].tolist(),first_force_N=load[0].tolist(),
              first_ms=[first(t,x,0) for x in live.T],first20_ms=[first(t,x,20) for x in live.T],
              four_wheel20_ms=first(t,live.all(1),20),settled100_ms=settled(t,load,z['vz_m_s']),
              peak100_N=peaks(100*MS),drop_mm=1000*float(initial-average(t,z['xyz'][:-1,2],start-500*MS,start)),
              static_speed_max_m_s=float(abs(z['vz_m_s'][static]).max()),
              maximum_drop_before_start_mm=1000*float(initial-z['xyz'][:static.stop,2].min()),
              root_force_check_max_N=float(abs(z['constraint_N']-load.sum(1)).max()),
              step_count=len(t)-1,cmd_sha256=digest([z['stamp'],z['cmd']]))
    intervals=[('initial100',0,100*MS),('before500',start-500*MS,start),
               ('transition',start,switch),('entry100',switch,switch+100*MS),
               ('entry200',switch+100*MS,switch+300*MS)]
    rows=[]
    for phase,lo,hi in intervals:
        f=average(t,load,lo,hi)
        share=average(t,live,lo,hi)
        row=dict(case=c['name'],variant=variant,phase=phase,start_ms=lo/MS,end_ms=hi/MS,
                 left_N=float(f[:2].sum()),right_N=float(f[2:].sum()),
                 left_minus_right_N=float(f[:2].sum()-f[2:].sum()),left_pct=float(100*f[:2].sum()/f.sum()),
                 all_active_pct=100*float(average(t,live.all(1),lo,hi)))
        for i,label in enumerate(ORDER):
            row[label+'_N']=float(f[i])
            row[label+'_active_pct']=float(share[i])*100
        rows.append(row)
    info['phases']=rows
    return info


def differences(c,runs):
    s0=int(c['switch']-c['t0'])
    a,b=runs['midNative'],runs['midCommon']
    # Conditions identical except for the intervention schedule until the first different MIT.
    np.testing.assert_array_equal(a['stamp'],b['stamp'])
    command=first_diff(a['stamp'],a['cmd'],b['cmd'])
    unique=np.setxor1d(a['t'],b['t'])
    require(command is not None and len(unique)>0,'no grid difference')
    equal,ia,ib=np.intersect1d(a['t'][:-1],b['t'][:-1],return_indices=True)
    split=int(unique[0])
    require(split==s0+6*MS and split<command,'bad switch boundaries')
    prior=equal[equal<split][-1]
    marks={}
    for k in ('q','dq','xyz','quat','gyro','load_N'):
        moment=first_diff(equal,a[k][ia],b[k][ib])
        require(moment is not None and moment>=prior,'pre-existing mismatch')
        if k!='load_N':
            require(moment>split,'state mismatch before split')
        marks[k]=float(moment-s0)/MS
    start=s0+300*MS
    def compare_state(z,r,stop):
        t,i,j=np.intersect1d(z['t'][:-1],r['t'][:-1],return_indices=True)
        i,j=i[t<=stop],j[t<=stop]
        v={}
        for key in ('load_N','xyz','dq','q','gyro'):
            delta=z[key][i]-r[key][j]
            v[key]=float(abs(delta).max())
        v['common_samples']=len(i)
        return v
    base,fine=runs['base500'],runs['base125']
    for k in ('stamp','cmd'):
        np.testing.assert_array_equal(base[k],fine[k])
    return dict(first_extra_ms=(split-s0)/MS,first_split_step_left_ms=float(prior-s0)/MS,
                first_diff_after_switch_ms=marks,first_mit_ms=(command-s0)/MS,
                until_first_mit=compare_state(a,b,command-1),through_300=compare_state(a,b,start),
                base_refined_until_switch=compare_state(base,fine,s0),
                base_refined_through_300=compare_state(base,fine,start))


def process(args):
    name,out,check=args
    c=tc.load_case(name)
    card,bot=tc.plant()
    require(dyn.model_fingerprint(bot)==card['profiles']['ref_j']['fingerprint'],'wrong model')
    length=((c['switch']-c['t0']+300*MS+499999)//500000)*500000
    runs={}
    record=dict(name=name,t0_ns=int(c['t0']),anchor_ns=int(c['anchor']),switch_ns=int(c['switch']),
                start_ns=int(c['bounds'][0]),input_sha256=c['meta']['native_sha256'],status='aborted',
                independent=False,physical_transfer=False,model=dyn.model_fingerprint(bot),variants={})
    for variant in VARIANTS:
        file=out/f'{name}-{variant}.npz'
        if check:
            with np.load(file,allow_pickle=False) as f:
                z=dict(f)
        else:
            z=replay(c,card,bot,variant,length)
        require(z['t'][-1]==length,'wrong horizon')
        verify(c,variant,z)
        if not check:
            np.savez(file,**z)
        record['variants'][variant]=dict(**metrics(c,variant,z),sha256=tc.sha(file))
        runs[variant]=z
    record['differences']=differences(c,runs)
    meta=out/f'{name}.json'
    if check:
        require(record==tc.read(meta),'changed diagnostics')
    else:
        write(meta,record)
    q=record['variants']['base500']
    print(name,'z',q['initial_z_m'],'gap',np.round(q['initial_gap_mm'],4),'loaded20',q['four_wheel20_ms'],
          'settled100',q['settled100_ms'],'L-R_N',round(q['phases'][1]['left_minus_right_N'],3),
          'first_diff',record['differences']['first_diff_after_switch_ms'],flush=True)
    return record


def fixed():
    require(manifest()==tc.read(UNIFIED/'contract.json'),'unexpected SR12 contract')
    return dict(archive_sha256=tc.sha(UNIFIED/'index.json'),native_sha256=tc.sha(NATIVE/'index.json'),
                code_sha256=tc.sha(Path(__file__)),order=ORDER,mu_version=MJ.__version__,numpy=np.__version__,
                cases=tc.CASES,variants=list(VARIANTS),independent=False,physical_transfer=False)


def main(out,check):
    contract=fixed()
    index=out/'index.json'
    if check:
        ix=tc.read(index)
        require(ix['contract']==contract,'contract changed')
        for path,want in ix['files'].items():
            require(tc.sha(out/path)==want,'changed output')
    else:
        out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(process,[(n,out,check) for n in tc.CASES]))
    require(fixed()==contract,'contract drift')
    phases=[]
    timing=[]
    for r in results:
        for k,z in r['variants'].items():
            phases.extend(z['phases'])
            for j,label in enumerate(ORDER):
                timing.append(dict(case=r['name'],variant=k,wheel=label,initial_z_m=z['initial_z_m'],
                                   gap_mm=z['initial_gap_mm'][j],first_force_N=z['first_force_N'][j],
                                   first_ms=z['first_ms'][j],first20_ms=z['first20_ms'][j],
                                   peak100_N=z['peak100_N'][j],four_wheel20_ms=z['four_wheel20_ms'],
                                   settled100_ms=z['settled100_ms'],mean_drop_mm=z['drop_mm']))
    for name,data in [('分段轮载.csv',phases),('建载时刻.csv',timing)]:
        if check:
            with (out/name).open(encoding='utf-8-sig') as f:
                require(list(csv.DictReader(f))==[{k:str(v) if v is not None else '' for k,v in row.items()}
                        for row in data],'different values')
        else:
            table(out/name,data)
    if not check:
        write(index,dict(contract=contract,files={p.name:tc.sha(p) for p in sorted(out.iterdir())}))
    print('checked' if check else 'generated',len(phases),len(timing))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=OUT)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--generate',action='store_true')
    opts=parser.parse_args()
    main(opts.folder,opts.check)
