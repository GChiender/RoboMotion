"""SR9 dynamics and simulated contact evidence under frozen coefficients."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import sys
from unittest.mock import patch
import numpy as np
from geometry import (bundle, build, PREV, TAGS, HERE, MJ, LIMBS, MS, dyn, HIPS, REAR,
                      read, sha, write, native, windows_checked)
from fit import history, sample, require_damping
from experiment import compare, enrich, phase_metrics, observe, edge_results
from metrics import travel

FL=dyn.JOINTS.index("FL_calf_joint")


class Monitor:
    """Only observe the pre-integration Euler forces. The knockout is separately tagged."""
    def __init__(self,m,start,release,knockout=False):
        self.t=release-start
        self.knockout=knockout
        self.floor=m.geom('floor').id
        self.gids=[m.geom(n+'_thigh_1').id for n in LIMBS]+[m.geom('FL_foot_0').id]
        self.vi=m.joint('FL_calf_joint').dofadr[0]
        self.dyn=np.empty(m.nv)
        self.wrench=np.zeros(6)
        self.rows=[]

    def __getattr__(self,name):
        return getattr(MJ,name)

    def mj_step(self,m,d):
        stamp=round(d.time*1e9)-self.t
        if self.knockout and stamp>=0:
            # Only in a private simulation. Native model has no body/body
            # collisions between these geoms and any other moving part.
            m.geom_contype[self.gids[0:4:2]]=0
            m.geom_conaffinity[self.gids[0:4:2]]=0
        MJ.mj_step(m,d)
        if stamp < -30*MS or stamp > 450*MS:
            return
        forces=[0.]*len(self.gids)
        for k,c in enumerate(d.contact):
            if self.floor not in c.geom:
                continue
            g=c.geom[0] if c.geom[1]==self.floor else c.geom[1]
            if g in self.gids:
                MJ.mj_contactForce(m,d,k,self.wrench)
                forces[self.gids.index(g)]+=self.wrench[0]
        v=self.vi
        friction=(d.efc_type==int(MJ.mjtConstraint.mjCNSTR_FRICTION_DOF))&(d.efc_id==v)
        MJ.mj_mulM(m,d,self.dyn,d.qacc)
        residual=(self.dyn[v]+d.qfrc_bias[v]-d.qfrc_passive[v]-d.qfrc_actuator[v]-d.qfrc_constraint[v])
        self.rows.append([stamp,*forces,d.efc_force[friction].sum(),d.qfrc_bias[v],
                          d.qfrc_actuator[v],d.qfrc_passive[v],residual])

    def trace(self,sim):
        a=np.asarray(self.rows)
        t=a[:,0].astype(np.int64)
        k=sim['t_ns'].searchsorted(t+self.t+sim['t_ns'][0])
        np.testing.assert_array_equal(sim['t_ns'][k]-sim['t_ns'][0]-self.t,t)
        np.testing.assert_allclose(a[:,8],sim['tau'][k,FL],atol=1e-10)
        if abs(a[:,-1]).max()>1e-6 or t[0]>=0 or t[-1]<299*MS:
            raise ValueError('force or time error')
        return dict(force_ns=t,normal_N=a[:,1:6],fl_dry_Nm=a[:,6],fl_bias_Nm=a[:,7],fl_motor_Nm=a[:,8],
                    fl_viscous_Nm=a[:,9],fl_residual_Nm=a[:,-1],fl_speed=sim['dq'][k,FL])


def digest(inputs):
    return hashlib.sha256(inputs[3].tobytes()+inputs[4].tobytes()).hexdigest()


def measure(job):
    src,out,c,tag,fixed=job
    robot,spec,cfg,study,p,index=bundle(src)
    profile=fixed['profiles'][tag]
    bot=build(robot,spec,p,profile)
    prev=src/PREV/'curves'/f'{c}-inertia.json'
    if sha(prev)!=index['table'][c]['inertia']:
        raise ValueError('reference changed')
    ref=read(prev)
    win=study['windows'].get(c)
    name='A' if win else c
    meta,w=native(src,name)
    if (meta['native_sha256']!=study['inputs'][name] or meta['urdf_sha256']!=cfg['urdf_sha256']
            or ref['input_sha256']!=meta['native_sha256']):
        raise ValueError('input changed')
    if win:
        a=win['anchor']
        release=win['release']
        require_damping(w['raw_target_send_ns'],w['raw_target'],release,win['stop'])
        inp,proof=windows_checked(meta,w,win)
        spans=win['spans']
    else:
        a=meta['anchors'][0]
        proof,inp=observe(w,meta,a,6 if c=='C' else 0)
        if inp is None:
            raise ValueError(proof)
        spans=[('rise6' if c=='C' else 'turn',a,inp[1]+1)]
    hist=history(w,inp)
    if (a!=ref['anchor_ns'] or digest(inp)!=ref['window']['command_sha256']
            or digest(hist)!=ref['history_sha256'] or proof['issues']):
        raise ValueError('changed MIT or audit')
    for key,val in inp[2].items():
        np.testing.assert_array_equal(val,hist[2][key])
    step=profile['step_ns']
    obs=Monitor(bot.model,hist[0],release) if win else MJ
    with patch.object(dyn,'STEP_NS',step):
        if dyn.model_fingerprint(bot)!=profile['fingerprint']:
            raise ValueError('profile mismatch')
        with patch.object(dyn,'mj',obs):
            sim=dyn.simulate(bot,*hist[:5],parameters=cfg['effective_parameters'])
    if np.diff(sim['t_ns']).max()>step:
        raise ValueError('grid changed')
    for j,n in enumerate(dyn.JOINTS):
        idx=hist[3].searchsorted(sim['t_ns']-cfg['effective_parameters'][n]['delay_ms']*MS,'right')-1
        np.testing.assert_array_equal(idx,sim['effective_command_index'][:,j])
    real=inp[5]
    result=dict(name=c,condition=tag,anchor_ns=a,window=dict(proof,command_sha256=digest(inp)),
                input_sha256=meta['native_sha256'],history_sha256=digest(hist),step_ns=step,
                fingerprint=profile['fingerprint'],prehistory_start_ns=int(hist[3][0]))
    if 'status' in ref:
        result['status']=ref['status']
    try:
        metrics,v=compare(meta,a,real,sim)
    except ValueError as e:
        if str(e)!='yaw singularity' or meta['kind']!='turn':
            raise
        result['invalid']='yaw singularity'
        v={k:sim[k] for k in ('t_ns','q','dq','quat_xyzw','gyro')}
    else:
        enrich(v,a,real,sim)
        result['metrics']=metrics
        result['phases']={k:phase_metrics(v,left-a,right-a) for k,left,right in spans}
        v={k:x for k,x in v.items() if '_geometry_' not in k}
        mask=real['tj']>=a
        np.testing.assert_array_equal(v['state_ns'],real['tj'][mask]-a)
        for field in ('dq','tau'):
            v['real_hip_'+field]=real[field][mask][:,HIPS]
            v['sim_hip_'+field]=sample(sim,real['tj'][mask],field,HIPS)
            v['real_fl_'+field]=real[field][mask,FL]
            v['sim_fl_'+field]=sample(sim,real['tj'][mask],field,[FL])[:,0]
    if win:
        result['release_ns']=release
        result['edges']={k:edge_results(w,inp,sim,l,r) for k,l,r in spans if k in ('rise','sit','release')}
        t=v['state_ns']-(release-a)
        result['travel_ns']={dyn.JOINTS[j]:{z:travel(t,v[z+'_q'][:,ix],sgn) for z in ('real','sim')}
                             for j,ix,sgn in zip(REAR,[3,9],[-1,1])}
        v.update(obs.trace(sim))
        if tag=='sr8':
            test=Monitor(bot.model,hist[0],release,True)
            with patch.object(dyn,'mj',test):
                alt=dyn.simulate(bot,*hist[:5],parameters=cfg['effective_parameters'])
            trace=test.trace(alt)
            np.testing.assert_array_equal(trace['force_ns'],v['force_ns'])
            if trace['normal_N'][:,[0,2]].any():
                raise ValueError('knockout still contacts')
            v['no_front_contact_fl_speed']=trace['fl_speed']
            v['no_front_contact_fl_force']=trace['normal_N'][:,0]
            first=np.flatnonzero(v['normal_N'][:,[0,2]].sum(axis=1)>0)[0]
            at=release+v['force_ns'][first]
            for key in ('t_ns','effective_command_index','command_index'):
                np.testing.assert_array_equal(sim[key],alt[key])
            for key in ('q','dq','tau','acc','gyro','quat_xyzw','base_xyz'):
                before=sim['t_ns']<at if key=='acc' else sim['t_ns']<=at
                np.testing.assert_array_equal(sim[key][before],alt[key][before])
    if tag=='sr8':
        for key in ('phases','metrics','edges','travel_ns','prehistory_start_ns','fingerprint'):
            if result.get(key)!=ref.get(key):
                raise ValueError(f'{c} SR8 mismatch: {key}')
    path=out/'curves'/f'{c}-{tag}.npz'
    np.savez_compressed(path,**v)
    result.update(curve=path.name,sha256=sha(path))
    write(path.with_suffix('.json'),result)
    print(c,tag,result.get('invalid','ok'),flush=True)
    return c,tag,sha(path.with_suffix('.json'))


def main(src,out):
    _,_,_,study,_,index=bundle(src)
    h=sha(out/'fixed.json')
    fixed=read(out/'fixed.json')
    if (fixed['previous_index_sha256']!=sha(src/PREV/'index.json') or
            any(sha(HERE/k)!=v for k,v in fixed['code'].items())):
        raise ValueError('changed inputs')
    for k,v in index['raw'].items():
        if sha(Path(k))!=v:
            raise ValueError(k)
    root=out/'curves'
    root.mkdir(exist_ok=False)
    cases=list(study['windows'])+[k for k in study['inputs'] if k!='A']
    table={c:{} for c in cases}
    jobs=[(src,out,c,tag,fixed) for c in cases for tag in TAGS]
    with ProcessPoolExecutor(8) as pool:
        for c,tag,value in pool.map(measure,jobs):
            table[c][tag]=value
    if sha(out/'fixed.json')!=h:
        raise ValueError('changed freeze')
    write(out/'index.json',dict(fixed_sha256=h,code_sha256=sha(Path(__file__)),
            table=table,joints=list(dyn.JOINTS),raw=index['raw']))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
