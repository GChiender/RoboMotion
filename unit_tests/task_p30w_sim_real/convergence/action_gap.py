"""Offline single-step analysis of the first SR12 N/U policy divergence."""
from pathlib import Path
import sys
import numpy as np
import cross_grid as cg
from cross_grid import MS, tc, dyn, s, require
from policy_input import Actor, DEFAULT, _checked, ort
sys.path.append('/home/operator/miniconda3/envs/isaaclab/lib/python3.11/site-packages')
try:
    import onnx
finally:
    sys.path.pop()
OUT=tc.SOURCE/'时步收敛与同指令复验/动作分歧'
GROUPS=('omega','gravity','positions','RL_calf_dq','RL_foot_dq','other_dq','previous','past4')

from math import comb
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import csv
import argparse
from policy_input import yaml

PARTS=(np.arange(3),np.arange(3,6),np.arange(6,18),[28],[32],
       np.setdiff1d(np.arange(18,34),[28,32]),np.arange(34,50))


def interpolate(t,x,query,ticks):
    j=t.searchsorted(query)
    require(np.all(np.diff(t)>0) and len(t)==len(x) and np.all(query>=t[0]) and np.all(query<ticks)
            and np.all(j<len(t)) and np.all(t[j]<=ticks),'missing causal sample')
    y=x[j].copy()
    use=query!=t[j]
    k=j[use]
    alpha=((query[use]-t[k-1])/(t[k]-t[k-1]))[:,None]
    y[use]=x[k-1]+alpha*(x[k]-x[k-1])
    return y


def sequence(x):
    padded=np.zeros((len(x)+4,x.shape[1]),dtype=x.dtype)
    padded[4:]=x
    return np.stack([padded[k:k+len(x)] for k in range(5)],axis=1)


def mix(n,u,mask):
    require(0<=mask<256 and np.array_equal(n[-1,50:],u[-1,50:]),'different upstream commands')
    v=n.copy()
    for i,j in enumerate(PARTS):
        if mask&(1<<i):
            v[-1,j]=u[-1,j]
    if mask&128:
        v[:-1]=u[:-1]
    return v


def split(values):
    rows=len(values)
    groups=rows.bit_length()-1
    require(rows==2**groups and groups>0,'incomplete intervention matrix')
    result=np.zeros((groups,values.shape[1]))
    for i in range(groups):
        for mask in range(rows):
            if not mask&(1<<i):
                result[i]+=(values[mask|(1<<i)]-values[mask])/(groups*comb(groups-1,mask.bit_count()))
    np.testing.assert_allclose(result.sum(axis=0),values[-1]-values[0],atol=1e-12,rtol=0)
    return result


def elu(x):
    y=x.copy()
    y[x<0]=np.expm1(x[x<0])
    return y


def fields():
    cfg=yaml.safe_load(_checked(DEFAULT,'policy.yaml'))
    scales=cfg['input_obs_scales_map']['actor_obs']
    require(cfg['obs_history_length']==dict(actor_obs=1,vae_obs=5)
            and scales==dict(base_ang_vel_nad=.25,projected_gravity_nad=1.,joint_pos_rel_nad=1.,
                             joint_vel_rel_nad=.05,actions_gt=.25,base_commands_gt=[1.,1.,1.])
            and cfg['input_obs_scales_map']['vae_obs']==scales
            and cfg['clip_obs']==cfg['clip_actions']==100 and cfg['action_pos_scale']==.25
            and cfg['action_vel_scale']==5. and cfg['joint_names'][10]=='RL_calf_joint'
            and cfg['joint_names'][14]=='RL_foot_joint','invalid policy contract')
    return tuple(cfg['joint_names'])


NAMES=fields()
SCALE=np.r_[np.full(12,.25),np.full(4,5.)]


class Tap:
    """Observe the inputs and action of the unchanged ONNX Runtime call."""
    def __init__(self,session):
        self.session=session
        self.frames=[]

    def run(self,outputs,inputs):
        raw=self.session.run(outputs,inputs)
        self.frames.append((inputs['actor_obs'][0].copy(),inputs['vae_obs'].reshape(5,53).copy(),raw[0][0].copy()))
        return raw


def network(session,current,hist):
    return session.run(['actions'],dict(actor_obs=current[None],vae_obs=hist.reshape(1,-1)))[0][0].astype(float)


def scalar_model(current,hist):
    """The archived graph, independently evaluated in float64 with float32 weights."""
    g=onnx.load_from_string(_checked(DEFAULT,'policy.onnx')).graph
    x={item.name:onnx.numpy_helper.to_array(item).astype(float) for item in g.initializer}
    x.update(actor_obs=current.astype(float),vae_obs=hist.reshape(1,-1).astype(float))
    taps={}
    for n in g.node:
        inputs=[x[k] for k in n.input]
        attrs={a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type=='Gemm' and attrs==dict(alpha=1.,beta=1.,transB=1):
            value=inputs[0]@inputs[1].T+inputs[2]
        elif n.op_type=='Elu' and attrs==dict(alpha=1.):
            value=elu(inputs[0])
        elif n.op_type=='Concat' and attrs==dict(axis=-1):
            value=np.concatenate(inputs,axis=-1)
        else:
            raise ValueError('unexpected ONNX graph operation')
        x[n.output[0]]=value
        taps[n.name]=value.ravel()
    return x['actions'].ravel(),taps


def inputs(c):
    name=c['name']
    path=cg.OUT/f'{name}.npz'
    require(tc.sha(path)==tc.read(cg.OUT/'index.json')['files'][path.name],'archive drift')
    old,record,stamps,commands=cg.feeds(c)
    with np.load(path,allow_pickle=False) as f:
        native=f['native']+c['anchor']
        columns=('q','dq','gyro','quat_xyzw')
        n=np.column_stack([f['NN_solver_'+k] for k in columns])
        u=np.column_stack([f['UU_solver_'+k] for k in columns])
        np.testing.assert_array_equal(commands['N'],f['cmd_N'])
        np.testing.assert_array_equal(commands['U'],f['cmd_U'])
    card,bot=tc.plant()
    params=deepcopy(card['effective_parameters'])
    for joint in s.WHEELS:
        params[joint]['delay_ms']=4.5
    sim=cg.replay(c,bot,params,stamps,commands['U'],'U')
    unified=sim['t_ns']
    full=np.column_stack([sim[k] for k in columns])
    np.testing.assert_array_equal(unified,old['U']['t']+c['anchor'])
    np.testing.assert_array_equal(full[cg.common_indices(native,unified)],u)
    sel=np.flatnonzero(c['mode'])
    ticks=c['ticks'][sel]
    query=c['state_time'][sel]
    imu=c['imu_time'][sel]
    np.testing.assert_array_equal(ticks,stamps[stamps.searchsorted(ticks)])
    out=dict(t=ticks-c['switch'],tj=query-c['switch'],ti=imu-c['switch'],yaw=c['yaw'][sel],
             solver_t=native-c['switch'],solver_dq_N=n[:,16:32],solver_dq_U=u[:,16:32])
    require(np.array_equal(np.diff(sel),np.ones(len(sel)-1)) and out['t'][0]==0,'mode change')
    for label,time,source in [('N',native,n),('U',unified,full)]:
        x=interpolate(time,source,query,ticks)
        omega=interpolate(time,source,imu,ticks)[:,32:]
        cmd=commands[label][stamps.searchsorted(ticks)][:,c['order']]
        out.update({label+'_q':x[:,:16][:,c['order']],label+'_dq':x[:,16:32][:,c['order']],
                    label+'_gyro':omega[:,:3],label+'_gravity':np.stack([tc.gravity(y) for y in omega[:,3:]]),
                    label+'_mit':cmd})
    return out


def process(data,label):
    actor=Actor(history_init='zero')
    tap=Tap(actor._session)
    actor._session=tap
    q,dq,gyro,gravity,ref=[data[label+'_'+key] for key in ('q','dq','gyro','gravity','mit')]
    result=[]
    for j,yaw in enumerate(data['yaw']):
        result.append(actor.step(gyro[j],gravity[j],q[j],dq[j],[0.,0.,yaw]))
    np.testing.assert_array_equal(np.array(result),ref)
    frame,hist,raw=(np.stack(v) for v in zip(*tap.frames))
    previous=np.vstack([np.zeros(16),np.clip(raw[:-1].astype(float),-100.,100.)])
    obs=np.c_[gyro*.25,gravity,q[:,:12]-actor.q0[:12],dq*.05,previous*.25,np.zeros((len(raw),2)),data['yaw']]
    np.testing.assert_array_equal(frame,np.clip(obs,-100.,100.).astype(np.float32))
    np.testing.assert_array_equal(hist,sequence(frame))
    np.testing.assert_array_equal((ref[:,:12,0]),actor.q0[:12]+.25*np.clip(raw[:,:12].astype(float),-100,100))
    np.testing.assert_array_equal((ref[:,12:,1]),5.*np.clip(raw[:,12:].astype(float),-100,100))
    require(frame.dtype==hist.dtype==raw.dtype==np.float32,'policy precision changed')
    data.update({label+'_scaled64':obs,label+'_obs':frame,label+'_hist':hist,label+'_action':raw})


def trigger(d):
    gap=abs(d['U_mit'][:,:12,0]-d['N_mit'][:,:12,0])
    first=np.flatnonzero(gap.max(axis=1)>.0001)
    require(len(first)>0 and first[0]>0,'no bracketed event')
    return int(first[0])


def attribute(d):
    session=Actor()._session
    i=trigger(d)
    n,u=d['N_hist'][i],d['U_hist'][i]
    def infer(x):
        return network(session,x[-1],x)
    def scaled(z):
        return SCALE*np.clip(z,-100.,100.)
    values=np.stack([infer(mix(n,u,mask)) for mask in range(256)])
    for label,k in [('N',0),('U',255)]:
        np.testing.assert_array_equal(values[k],d[label+'_action'][i])
        frame=d[label+'_scaled64']
        hist=sequence(np.clip(frame,-100.,100.))[i]
        actual=d[label+'_hist'][i]
        full,traces=scalar_model(hist[-1:],hist)
        typed,_=scalar_model(actual[-1:],actual)
        np.testing.assert_allclose(typed,values[k],rtol=0,atol=1e-5)
        d[label+'_float64']=full
        d[label+'_input32']=typed
        for key,layer in traces.items():
            d[label+'_layer'+key.replace('/','_')]=layer
    d['shapley']=split(scaled(values))
    d['subsets']=values
    d['path']=np.stack([network(session,n[-1],n),network(session,u[-1],n),
                        network(session,n[-1],u),network(session,u[-1],u)])
    only=[]
    minus=[]
    for j in range(16):
        x,y=n.copy(),u.copy()
        x[-1,18+j]=u[-1,18+j]
        y[-1,18+j]=n[-1,18+j]
        only.append(scaled(infer(x))-scaled(values[0]))
        minus.append(scaled(values[-1])-scaled(infer(y)))
    d['dq_only']=np.stack(only)
    d['dq_remove']=np.stack(minus)


def key_report(d):
    i=trigger(d)
    old=d['N_mit'][:,:12,0]
    new=d['U_mit'][:,:12,0]
    gap=new-old
    j=int(abs(gap[i]).argmax())
    actor=d['path']
    y0=.25*(actor[-1,j]-actor[0,j])
    pair=.25*(d['U_float64'][j]-d['N_float64'][j])
    typed=.25*(d['U_input32'][j]-d['N_input32'][j])
    def absmax(key):
        return float(max(abs(d[k+'_'+key]).max() for k in ('N','U')))
    delta=d['U_dq'][i]-d['N_dq'][i]
    highest=int(abs(delta).argmax())
    at=int(np.flatnonzero(abs(d['solver_dq_N']-d['solver_dq_U']).max(1)>.01)[0])
    axis=int(abs(d['solver_dq_N'][at]-d['solver_dq_U'][at]).argmax())
    prev=(d['U_action'][i-1]-d['N_action'][i-1]).astype(float)
    cast=max(float(abs(d[k+'_scaled64']-d[k+'_obs']).max()) for k in ('N','U'))
    return dict(walking_ticks=len(old),first_dq_ms=int(d['solver_t'][at])/MS,first_dq_axis=dyn.JOINTS[axis],
                previous_tick_ms=int(d['t'][i-1])/MS,
                tick_ms=int(d['t'][i])/MS,state_ms=int(d['tj'][i])/MS,imu_ms=int(d['ti'][i])/MS,
                age_ms=int(d['t'][i]-d['tj'][i])/MS,peak_leg_axis=NAMES[j],
                previous_max_leg_gap_rad=float(abs(gap[i-1]).max()),
                leg_gap_rad=float(gap[i,j]),max_observed_dq_axis=NAMES[highest],
                max_observed_dq_signed_delta=float(delta[highest]),RL_calf_dq_delta=float(delta[10]),
                RL_foot_dq_delta=float(delta[14]),peak_prior_delta=float(abs(prev).max()),
                max_abs_obs=absmax('scaled64'),max_abs_action=absmax('action'),
                max_obs_cast_error=cast,output_gap_fp64_rad=float(pair),
                cast_gap_change_rad=float(typed-pair),arithmetic_gap_change_rad=float(y0-typed),
                actor_path_rad=float(.25*(actor[1,j]-actor[0,j])),
                vae_path_rad=float(.25*(actor[2,j]-actor[0,j])),
                path_interaction_rad=float(.25*(actor[3,j]-actor[2,j]-actor[1,j]+actor[0,j])),
                **{k+'_rad':float(d['shapley'][j0,j]) for j0,k in enumerate(GROUPS)})


def transition(d):
    """Interpolate inputs only. No intermediate point represents a measured sample."""
    i=trigger(d)
    n,u=d['N_hist'][i].astype(float),d['U_hist'][i].astype(float)
    session=Actor()._session
    alf=np.linspace(0.,1.,17)
    mixed=np.stack([n+(u-n)*k for k in alf]).astype(np.float32)
    output=np.stack([network(session,x[-1],x) for x in mixed])
    np.testing.assert_array_equal(output[[0,-1]],d['subsets'][[0,-1]])
    d['line']=output


def reports(name,d):
    i=trigger(d)
    threshold_gap=abs(d['N_mit'][:,:12,0]-d['U_mit'][:,:12,0])
    target=int(threshold_gap[i].argmax())
    row=dict(case=name,**key_report(d))
    target_line=(d['line'][:,target]-d['line'][0,target])*.25
    row['interpolation_nonlinear_residual_rad']=float(abs(
        target_line-np.linspace(0.,target_line[-1],len(target_line))).max())
    row['interpolation_monotone']=bool(np.all(np.diff(target_line)*target_line[-1]>0))
    rows=[row]
    axes=[]
    limits=[]
    layers=[]
    history=[]
    for j,joint in enumerate(NAMES):
        idx=dyn.JOINTS.index(joint)
        col=0 if j<12 else 1
        direction='rad' if j<12 else 'rad/s'
        old=d['N_mit'][:,j,col]
        new=d['U_mit'][:,j,col]
        gap=new-old
        speed=d['U_dq'][:,j]-d['N_dq'][:,j]
        fb=d['solver_dq_U'][:,idx]-d['solver_dq_N'][:,idx]
        def onset(values,times,threshold):
            when=cg.first(times,values,threshold)
            return when/MS if when is not None else None
        axes.append(dict(case=name,axis=joint,unit=direction,tick_ms=float(d['t'][i]/MS),
            first_solver_dq_gt_0p01_ms=onset(fb,d['solver_t'],.01),
            first_observed_dq_gt_0p01_ms=onset(speed,d['tj'],.01),
            N_dq=float(d['N_dq'][i,j]),U_dq=float(d['U_dq'][i,j]),dq_gap=float(speed[i]),
            normalized_dq_gap=float(d['U_obs'][i,18+j]-d['N_obs'][i,18+j]),
            prev_command_gap=float(gap[i-1]),N_command=float(old[i]),U_command=float(new[i]),
            command_gap=float(gap[i]),N_step=float(old[i]-old[i-1]),U_step=float(new[i]-new[i-1]),
            N_raw=float(d['N_action'][i,j]),U_raw=float(d['U_action'][i,j]),
            dq_only_RL_calf_rad=float(d['dq_only'][j,target]),
            dq_remove_RL_calf_rad=float(d['dq_remove'][j,target]),
            **{key+'_effect':float(d['shapley'][k,j]) for k,key in enumerate(GROUPS)}))
        for cut in ((.0001,.00025,.0005,.001,.002,.005,.01) if j<12 else (.001,.01,.1,1.)):
            limits.append(dict(case=name,axis=joint,unit=direction,threshold=cut,
                               first_tick_ms=onset(gap,d['t'],cut)))
    for key in sorted(k for k in d if k.startswith('N_layer')):
        old,new=d[key],d['U'+key[1:]]
        layers.append(dict(case=name,layer=key[len('N_layer'):],width=len(old),
            abs_max_change=float(abs(new-old).max()),l2_change=float(np.linalg.norm(new-old)),
            sign_flips=int(np.count_nonzero(np.signbit(new)!=np.signbit(old)))))
    for j in range(i-1,i+1):
        for col in range(53):
            n=d['N_scaled64'][j,col]
            u=d['U_scaled64'][j,col]
            history.append(dict(case=name,tick_ms=float(d['t'][j]/MS),column=col,
                 N_scaled=float(n),U_scaled=float(u),gap=float(u-n),
                 N_float32=float(d['N_obs'][j,col]),U_float32=float(d['U_obs'][j,col])))
    return rows,axes,limits,layers,history


def generate(name):
    c=tc.load_case(name)
    d=inputs(c)
    for k in ('N','U'):
        process(d,k)
    attribute(d)
    transition(d)
    summary=reports(name,d)
    print(name,len(d['t'])*2,summary[0][0]['tick_ms'],summary[0][0]['leg_gap_rad'],flush=True)
    np.savez(OUT/f'{name}.npz',**d)
    return summary


FILES=('首个动作差异.csv','逐轴差异.csv','逐轴首次越阈.csv','网络中间层.csv','输入观测.csv')


def version():
    require(cg.fixed()==tc.read(cg.OUT/'contract.json'),'source mismatch')
    return dict(input_sha256=tc.sha(cg.OUT/'index.json'),source_sha256=tc.sha(Path(__file__)),
                model_sha256=tc.sha(DEFAULT/'policy.onnx'),config_sha256=tc.sha(DEFAULT/'policy.yaml'),
                cases=tc.CASES,ort=ort.__version__,onnx=onnx.__version__,names=list(NAMES),
                groups=list(GROUPS),independent=False,physical_transfer=False,
                scope='aborted_C_development_mid_walk_only')


def run():
    metadata=version()
    OUT.mkdir(exist_ok=False)
    cg.write(OUT/'contract.json',metadata)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(generate,tc.CASES))
    for i,f in enumerate(FILES):
        cg.table(OUT/f,[row for trial in result for row in trial[i]])
    require(metadata==version(),'input drift')
    cg.write(OUT/'index.json',dict(files={p.name:tc.sha(p) for p in sorted(OUT.iterdir())},
             independent=False,physical_transfer=False))


def check():
    import math
    require(tc.read(OUT/'contract.json')==version(),'contract mismatch')
    ix=tc.read(OUT/'index.json')
    require(len(ix['files'])==10 and not ix['independent'] and not ix['physical_transfer'],'wrong scope')
    for name,sha in ix['files'].items():
        require(tc.sha(OUT/name)==sha,'file modified')
    result=[]
    session=Actor()._session
    for name in tc.CASES:
        with np.load(OUT/f'{name}.npz',allow_pickle=False) as f:
            d=dict(f)
        c=tc.load_case(name)
        old,_,stamps,commands=cg.feeds(c)
        ticks=c['ticks'][c['mode']]
        np.testing.assert_array_equal(ticks-c['switch'],d['t'])
        for k in ('N','U'):
            mit=commands[k][stamps.searchsorted(ticks)][:,c['order']]
            np.testing.assert_array_equal(mit,d[k+'_mit'])
            x=d[k+'_hist']
            np.testing.assert_array_equal(x[:,-1],d[k+'_obs'])
            np.testing.assert_array_equal(x[1:,:-1],x[:-1,1:])
            require(not x[0,:-1].any(),'invalid initialization')
            actions=np.stack([network(session,z[-1],z) for z in x])
            np.testing.assert_array_equal(actions,d[k+'_action'])
            np.testing.assert_array_equal(Actor().q0[:12]+actions[:,:12]*.25,mit[:,:12,0])
            np.testing.assert_array_equal(actions[:,12:]*5.,mit[:,12:,1])
        i=trigger(d)
        n,u=d['N_hist'][i],d['U_hist'][i]
        for mask in range(256):
            z=mix(n,u,mask)
            np.testing.assert_array_equal(network(session,z[-1],z),d['subsets'][mask])
        # Independently derive each contribution from group sizes and factorial weights.
        for group in range(8):
            value=np.zeros(16)
            for mask in range(256):
                if mask&(1<<group):
                    count=mask.bit_count()
                    weight=math.factorial(count-1)*math.factorial(8-count)/math.factorial(8)
                    value+=(d['subsets'][mask]-d['subsets'][mask^(1<<group)])*weight*SCALE
            np.testing.assert_allclose(value,d['shapley'][group],atol=1.e-12,rtol=0)
        ref={k:v.copy() for k,v in d.items()}
        attribute(ref)
        transition(ref)
        for key in ref:
            np.testing.assert_array_equal(ref[key],d[key])
        result.append(reports(name,d))
        print('CHECKED',name,len(ticks)*2,256)
    for i,filename in enumerate(FILES):
        expected=[{key:str(x) if x is not None else '' for key,x in row.items()}
                  for trial in result for row in trial[i]]
        with (OUT/filename).open(encoding='utf-8-sig') as f:
            require(list(csv.DictReader(f))==expected,'table mismatch')
        print('TABLE',filename,len(expected))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--run',action='store_true')
    flags.add_argument('--check',action='store_true')
    check() if parser.parse_args().check else run()
