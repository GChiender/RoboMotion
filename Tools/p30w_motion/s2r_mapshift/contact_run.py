"""Time-synchronised SR9 hold replays. No measurement after the seed enters the simulation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import mujoco as mj
import numpy as np
from s2r_obstruction import motion_run as prev
from s2r_obstruction.motion_run import (AXES,COAST,LEADS,LAG,TRAIN,TEST,ABORT,MS,STEP,
    at_joint,coast,coast_source,dr,estimated,held,predicted,real,read,rms,sample,save,sha,
    vertical,write,replay,measured,clearances)
from s2r_coast.load_contact import normals
from .contact_solver import ARMS,build,check

HERE=prev.HERE.parents[1]/'task_p30w_s2r_mapshift/contact'
PIN='18e255d118c50a69779436e924a6c9c3bf39b5b8f0378dc42f60efa6a8cf7dbe'
BASE='9da2a9c9f4f4f8719bd71fa5baf04fa9da15e28e547d69bf4d989883c414177d'
TABLES=('回放','逐轴','轮载','初态','前窗','候选')
LEGS=('FL','FR','RL','RR')

def pins():
    files=[Path(__file__).with_name(n+'.py') for n in ('contact','contact_solver','contact_run','contact_review')]
    return {f.name:sha(f) for f in [HERE/'plan.md',*files]}

def verify():
    check(sha(prev.HERE/'SHA256SUMS')==BASE and sha(prev.HERE.parent/'SHA256SUMS')==PIN,'upstream')
    for row in (prev.HERE/'SHA256SUMS').read_text().splitlines():
        h,name=row.split('  ',1)
        check(sha(real.ROOT/name)==h,'upstream change')
    check(pins()==json.loads((HERE/'frozen.json').read_text()),'protocol drift')
    check(all(k[:2]==LEGS[i%4] for i,k in enumerate(AXES)),'mapping')
    prev.verify()

def trial(key):
    w,ids=dr.world()
    index={g:n for n,g in enumerate(ids)}
    anchors={(int(r['lead']),r['arm']):r for r in read(prev.HERE/'正式/回放.csv')
             if r['key']==key and r['arm'] in ('base','gap')}
    masks={(int(r['lead']),int(r['bits'])):r for r in read(prev.HERE/'正式/组合.csv')
           if r['key']==key and int(r['bits']) in (2,15)}
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    hold=int(row['hold'])
    sign=int(row['sign'])
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'raw conflicts')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    check(not j[:,:,6].any() and not dr.s.jumps(u[mt.searchsorted(hold-340*MS):mt.searchsorted(hold+410*MS)]),
          'fault or target jump')
    h=mt.searchsorted(hold)
    steady=(u[:,12:,1]==0)&(u[:,12:,3]==0)&(u[:,12:,4]==5)
    check(mt[h]==hold and not steady[h-1].all() and steady[h:].all(),'hold')
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    raw=estimated(w,z,at_joint(t,jt,j,'last'))
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    expected=np.c_[j[st,:12,0],j[st,12:,1]]
    stop=int(np.abs(t-(hold+180*MS)).argmin())
    out=defaultdict(list)
    for lead in LEADS:
        ref=anchors[lead,'base']
        ii,jj=dr.s.locate(it,jt,hold,lead*MS,10*MS,4*MS)
        at=it[ii];mid=mt.searchsorted(at,'right')
        tag=dict(key=key,session=key[0],lead=lead,seed=at,status=ref['status'])
        initial,reports,history,scan=build(tag,w,ids,it[:ii+1],imu[:ii+1],jt[:jj+1],j[:jj+1],mt[:mid],u[:mid])
        out['前窗'].extend(history);out['初态'].extend(reports);out['候选'].extend(scan)
        post=measured(w,ids,imu[ii:ii+5],it[ii:ii+5],jt,j)
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
        target=real.fingerprint(grid,tape)
        ix=grid.searchsorted(t,'right')-1
        check(ref['source']==src and ref['target']==target and int(ref['seed'])==at
              and (ref['status']=='aborted')==(key in ABORT),'paired tape')
        for arm,d in initial.items():
            forces=[];wheel=[];end=[]
            def monitor(n,state):
                if n<40:
                    forces.append(state.qfrc_constraint[2])
                    wheel.append(normals(w.model,state,index))
                if n==39:end.append(float(state.qvel[2]))
            x,tau=replay(w,d,tape,monitor)
            contact=np.array(wheel)
            check(np.max(np.abs(contact.sum(axis=1)-forces))<1.e-7,'load closure')
            dv=end[0]-d.qvel[2]
            force=np.mean(forces)
            view=x[ix]
            sim=predicted(w,view)
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            tilt=np.degrees(np.arccos(np.clip((vertical(view[:,[4,5,6,3]])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            state=sample(grid,x,times,STEP)
            err=np.c_[state[:,10:22],state[:,38:42]]-expected
            gaps=clearances(w,ids,d)
            shown=dict(**tag,arm=arm,hold=hold,feedback=jt[jj],history_start=it[ii-8],previous_mit=mt[mid-1],
                   start_ns=t[0],end_ns=t[-1],history=real.fingerprint(it[ii-8:ii+1],imu[ii-8:ii+1],
                           jt[jt.searchsorted(history[0]['joint']):jj+1],j[jt.searchsorted(history[0]['joint']):jj+1],
                           mt[mt.searchsorted(it[ii-8]-8*MS):mid],u[mt.searchsorted(it[ii-8]-8*MS):mid]),
                   target=target,source=src,trace=real.fingerprint(x,tau),
                   measured=truth[-1],sim=angles[-1],err=angles[-1]-truth[-1],abs_deg=abs(angles[-1]-truth[-1]),
                   err180=angles[stop]-truth[stop],entry_h=(sim[0,1]-raw[0,1])*sign,
                   tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                   gyro=rms(view[:,7:10]-z[:,3:6]),yaw_rms=rms(angles-truth),gap=min(gaps),
                   height=d.qpos[2],vz=d.qvel[2],real_force=post['force'],real_dv=post['dv'],
                   sim_force=force,sim_dv=dv,force_err=force-post['force'],
                   last_err=force-post['prev'],dv_err=dv-post['dv'])
            if (lead,arm) in anchors:
                check(all(str(shown[k])==anchors[lead,arm][k] for k in ('trace','target','source','seed',
                       'measured','sim','leg','wheel','gyro','entry_h','err','tilt','feedback','end_ns',
                       'start_ns','sim_force','sim_dv','force_err','dv_err')),'reference '+key+arm)
            if arm in ('fr_pose','aligned_pose'):
                prev_row=masks[lead,2 if arm=='fr_pose' else 15]
                check(prev_row['trace']==shown['trace'],'pose alignment')
            out['回放'].append(shown)
            out['逐轴'].extend(dict(**tag,arm=arm,axis=name,unit='rad' if a<12 else 'rad/s',
                    rmse=rms(err[:,a]),bias=err[:,a].mean(),peak=max(abs(err[:,a]))) for a,name in enumerate(AXES))
            for k,leg in enumerate(LEGS):
                loads=contact[:,k];nz=np.flatnonzero(loads>0.)
                out['轮载'].append(dict(**tag,arm=arm,leg=leg,gap_mm=1000*gaps[k],initial_n=loads[0],
                    first_step=int(nz[0]) if nz.size else -1,active=nz.size,first20_n=loads.mean(),peak_n=loads.max()))
    check(locks==json.loads((COAST/'补充来源.json').read_text()),'source changed')
    return out

def freeze(dest):
    return dict(train=list(TRAIN),development=list(TEST),primary='solved',arms=list(ARMS),
                input=BASE,code=pins(),files={k:sha(dest/('C组'+k+'.csv')) for k in TABLES})

def run(dest):
    verify()
    dest.mkdir()
    rows=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            if keys==TEST:
                check(json.loads((dest/'冻结.json').read_text())==freeze(dest),'C freeze')
            for key,data in zip(keys,pool.map(trial,keys),strict=True):
                for name,vals in data.items():rows[name].extend(vals)
                print(key,len(data['回放']),flush=True)
            if keys==TRAIN:
                for k in TABLES:save(dest/('C组'+k+'.csv'),rows[k])
                write(dest/'冻结.json',freeze(dest))
                print('frozen',sha(dest/'冻结.json'),flush=True)
    verify()
    for name in TABLES:save(dest/(name+'.csv'),rows[name])
    print('done',len(rows['回放']),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
