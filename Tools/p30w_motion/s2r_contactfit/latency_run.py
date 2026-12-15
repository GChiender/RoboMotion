"""Same measured MIT, floating base, original identity, and isolated simulated ablations."""
from functools import lru_cache
from unittest.mock import patch
import hashlib
import numpy as np
from .latency_sources import (stand,raw,dyn,MS,SWITCHES,require,jr,table,sha,write,Path,
                              analyze,sys,csv,WORK,ProcessPoolExecutor)
from . import latency,latency_sources

TAGS=('factory','sr9','common5')
STARTS=(40,90)


def read(f):
    with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))


@lru_cache(maxsize=1)
def models():
    card,bots=stand._load(stand.SOURCE)
    require(card['urdf_sha256']==raw.SHA==sha(raw.URDF),'source')
    par=card['effective_parameters']
    change={k:dict(v,delay_ms=5)for k,v in par.items()}
    return dict(factory=(dyn.load_model(raw.URDF),None),sr9=(bots['ref_j'],par),common5=(bots['ref_j'],change))


def load(src,name):
    with np.load(src/'实测.npz')as z:
        w={k[len(name)+1:]:z[k]for k in z.files if k.startswith(name+'_')}
    require(w['joint_names'].tolist()==dyn.JOINTS and w['target_fields'].tolist()==list(dyn.TARGET_FIELDS)
            and w['imu_fields'].tolist()==list(dyn.IMU_FIELDS),'axes')
    return w


def prepare(w,history):
    at=int(w['onset'])
    st=w['state_send_ns'];rx=w['state_mono_ns']
    record=stand.envelope(w['state_fields'],w['state'],w['joint_names'],w['target_fields'],w['imu_fields'])
    for k in ('joint_names','target_fields','imu_fields'):record[k]=w[k]
    for key in ('state','target','imu'):
        a='' if key=='state'else 'raw_'+key+'_'
        for clock in ('send_ns','mono_ns'):record[a+clock]=w[key+'_'+clock]
        if key!='state':record['raw_'+key]=w[key]
    idx=np.argsort(abs(st-(at-history*MS)))
    for j in idx:
        t=int(st[j])
        if not at-(history+10)*MS<t<at-32*MS:continue
        if all(record[p+'_mono_ns'][record[p+'_send_ns'].searchsorted(t,'right')-1]<rx[j]
               for p in ('raw_target','raw_imu')):break
    else:raise ValueError('no valid initialization')
    record.update(t0_ns=t,t1_ns=at+100*MS)
    v=dyn.inputs(record,history_ns=8*MS)
    require(v[0]==t==v[5]['tj'][0] and v[3][0]<=t-8*MS,'causal')
    return v[:5]


def store_pair(out,real,sim,prefix=''):
    paired=latency.pair(real,sim)
    for label,v in [('actual',real),('sim',sim)]:
        q=prefix+label+'_'
        for k in ('status','channel','delay_ms','confirmation_ns','q_threshold_rad',
                  'dq_threshold_rad_s','command_effort_change_nm_at_baseline'):out[q+k]=v.get(k)
        out[q+'lower_ms']=(v.get('interval_ms')or[None])[0]
    for j,k in enumerate(('delta_ms','low_ms','high_ms','whole_ok')):
        out[prefix+k]=paired[j]if paired else None
    return paired


def run(job):
    dest,scene,long=job
    w=load(dest,scene)
    stamp=int(w['onset']);t=w['state_send_ns']
    for k in ('target','state','imu'):
        n=w[k+'_send_ns'].searchsorted(stamp+100*MS,'right')
        for suffix in ('','_send_ns','_mono_ns','_line'):w[k+suffix]=w[k+suffix][:n]
    speed_edges=analyze(w)
    event=latency_sources.declarations(w)
    rows=[];states={};logs=[];effects=[]
    for lead in ((1000,2000) if long else STARTS):
        a,b,state,tx,u=prepare(w,lead)
        name=f'pre{lead}_'
        states.update({name+'mit':u,name+'clock':tx})
        for tag,(bot,par) in models().items():
            delay=dyn.parameter_arrays(par)[0]
            stem=name+tag+'_'
            ctx=dict(scene=scene,model=tag,start=lead,at=stamp,initial_ns=a)
            sim=dyn.simulate(bot,a,b,state,tx,u,parameters=par)
            grid=sim['t_ns']
            k=stand.effective(grid,tx,delay)
            np.testing.assert_array_equal(k,sim.get('effective_command_index',sim['command_index'][:,None].repeat(16,axis=1)))
            require(np.diff(grid).max()<=500000 and a==grid[0] and b==grid[-1],'support')
            states[stem+'index']=k
            for key in ('t_ns','q','dq','gyro','quat_xyzw','base_xyz'):states[stem+key]=sim[key]
            logs.append(dict(ctx,steps=len(grid)-1,model_hash=dyn.model_fingerprint(bot),
                 mit_hash=hashlib.sha256(tx.tobytes()+u.tobytes()).hexdigest()))
            obs=analyze(w,sim)
            for j,n in enumerate(raw.NAMES):
                item=dict(ctx,joint=n,lag_ms=delay[j]/MS)
                real=obs[n]['real'];est=obs[n]['sim']
                require(real==speed_edges[n]['real'],'actual labels')
                store_pair(item,real,est)
                limits=np.maximum(*[np.array([p.get('q_threshold_rad',jr.FLOOR[0]),
                         p.get('dq_threshold_rad_s',jr.FLOOR[1])])for p in (real,est)])
                single=dict(changes=[z for z in event['changes']if z['joint']==n])
                with patch.object(jr,'FLOOR',limits):
                    same=jr.estimate_response(w,single,sim)['joints'][0]
                store_pair(item,same['real'],same['sim'],'matched_')
                rows.append(item)
            if scene not in SWITCHES or scene.startswith('B'):continue
            def alt(axis):
                altered=latency.intervention(tx,u,stamp,axis)
                r=dyn.simulate(bot,a,b,state,tx,altered,parameters=par)
                i=grid.searchsorted(stamp)
                for f in ('q','dq','t_ns'):
                    np.testing.assert_array_equal(r[f][:i],sim[f][:i])
                return r
            none=alt(None)
            states[stem+'held_time']=none['t_ns']
            states[stem+'held_dq']=none['dq']
            for j,n in enumerate(raw.NAMES):
                e=obs[n]['real']
                if e['status']!='estimated':continue
                require(e['channel']=='dq','speed only')
                one=alt(j)
                states[stem+str(j)+'_solo_t']=one['t_ns']
                states[stem+str(j)+'_solo_dq']=one['dq']
                sim_x,other,held=[jr._sample_model(r,j,jr._feedback(w,j),False)[1][:,1]for r in (sim,one,none)]
                i=t.searchsorted(e['first_feedback_ns'])
                j0=t.searchsorted(stamp-30*MS)
                j1=t.searchsorted(stamp)
                window=slice(i,i+3)
                require(t[i]==e['first_feedback_ns']and t[i+2]==e['confirmation_ns'],'alignment')
                sign=np.sign(e['command_effort_change_nm_at_baseline'])
                lim=max(e['dq_threshold_rad_s'],obs[n]['sim']['dq_threshold_rad_s'])
                baseline=np.median(sim_x[j0:j1])
                effects.append(dict(ctx,joint=n,observed_ms=e['delay_ms'],threshold=lim,
                    original_min=(sign*(sim_x[window]-baseline)).min(),
                    removed_min=(sign*(other[window]-baseline)).min(),
                    fixed_min=(sign*(held[window]-baseline)).min(),
                    contribution_min=(sign*(sim_x[window]-other[window])).min()))
    with (dest/(scene+('_long' if long else '')+'.npz')).open('xb')as f:np.savez_compressed(f,**states)
    print(scene,len(rows),len(effects),flush=True)
    return rows,logs,effects


def main(dest):
    scenes=[z['scene']for z in read(dest/'来源.csv')if not z['source'].endswith('T') and not z['scene'].endswith('_control')]
    require(len(scenes)==21,'deduplicated event count')
    config=dict(urdf=raw.SHA,inputs=sha(dest/'实测.npz'),models={k:dict(fingerprint=dyn.model_fingerprint(v),
       physical=p)for k,(v,p)in models().items()},scripts={f.name:sha(f)for f in [Path(p.__file__)for p in
       (jr,dyn,raw,stand,latency,latency_sources)]+[Path(__file__),WORK/'probe.py',WORK/'plan.md',WORK/'long.md']})
    write(dest/'模型依据.json',config)
    with ProcessPoolExecutor(5)as pool:results=list(pool.map(run,[(dest,n,True)for n in SWITCHES[1:]]+[(dest,n,False)for n in scenes]))
    for name,rows in zip(('配对','仿真','单轴去除'),zip(*results),strict=True):
        table(dest/(name+'.csv'),[q for sub in rows for q in sub])


if __name__=='__main__':main(Path(sys.argv[1]))
