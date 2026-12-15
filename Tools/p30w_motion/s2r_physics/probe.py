"""Post-freeze contact audit only. Repeat a prefix, checking exact saved state identity."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import mujoco as mj
import p30_pair as p
import launch
from score_case import read, gravity
from report import save_csv

def sustained(t,mask,ms):
    """First qualifying interval of piecewise-constant samples, in seconds."""
    i=np.diff(np.r_[False,mask[:-1],False].astype(int))
    b=np.flatnonzero(i>0)
    e=np.flatnonzero(i<0)
    a=b[t[e]-t[b]>=ms*p.MS]
    return float(t[a[0]]/p.NS) if a.size else None

class Contacts:
    def __init__(self,robot):
        self.floor=robot.model.geom('floor').id
        self.names=['FL','RL','FR','RR']
        self.index={robot.model.geom(n+'_foot_0').id:i for i,n in enumerate(self.names)}
        self.normal=[]
        self.force=np.zeros(6)

    def __getattr__(self,k):
        return getattr(mj,k)

    def mj_step(self,m,d):
        mj.mj_step(m,d)
        # Euler holds the pre-integration constraint forces here.
        n=np.zeros(5)
        for i in range(d.ncon):
            a,b=d.contact[i].geom
            if a!=self.floor and b!=self.floor:continue
            k=self.index.get(b if a==self.floor else a,4)
            mj.mj_contactForce(m,d,i,self.force)
            n[k]+=self.force[0]
        self.normal.append(n)

def audit(args):
    group,name=args
    root=p.OUT/'v1'
    path=root/group/name
    metadata=read(path/'run.json')
    profile=metadata['parameters']
    w=p.cut(p.load(),metadata['group'])
    robot,params=p.configure(p.model_set(),profile)
    left=int(w['gates'][0,0])
    t0=w['t0'];t1=left+5*p.NS
    grid=launch.CommonClock(t0,t1,w['tc'],w['u'])
    observer=Contacts(robot)
    with patch.object(p.dyn,'mj',observer), patch.object(p.dyn,'np',grid if profile!='factory' else np):
        sim=p.simulate(robot,params,t0,t1,w['initial'],w['tc'],w['u'])
    with np.load(path/'trajectory.npz') as archive:
        for k in ('t_ns','q','dq','base_xyz','quat_xyzw'):
            p.require(np.array_equal(sim[k][:-1],archive[k][:len(observer.normal)]),'trajectory mismatch')
    ts=sim['t_ns']-left
    load=np.array(observer.normal)
    np.savez_compressed(root/'contacts'/(group+'_'+name+'.npz'),t_ns=sim['t_ns'],normal_N=load,
                        columns=np.asarray(observer.names+['other']))
    regions={'front':[0,2],'rear':[1,3],'left':[0,1],'right':[2,3]}
    row={'group':group,'profile':name}
    for k,ii in regions.items():
        row['unload_'+k+'_s']=sustained(ts,np.r_[load[:,ii].sum(axis=1)<1,False],50)
    row['nonwheel_contact_s']=sustained(ts,np.r_[load[:,4]>=1,False],50)
    g=gravity(sim['quat_xyzw'])
    for k,v in [('roll',np.arctan2(g[:,1],g[:,2])),('pitch',np.arcsin(np.clip(-g[:,0],-1,1)))]:
        v=np.degrees(v)
        row[k+'_5_s']=sustained(ts,np.abs(v)>5,50)
        row[k+'_10_s']=sustained(ts,np.abs(v)>10,50)
        for j in [0,1,2,3,4]:
            row[k+'_'+str(j)+'s_deg']=float(np.interp(j*p.NS,ts,v))
    print(group,name,{k:round(v,4) if v is not None else None for k,v in row.items() if k.endswith('_s')},flush=True)
    return row

if __name__=='__main__':
    root=p.OUT/'v1'
    (root/'contacts').mkdir()
    cases=[(k,n) for k in ('fit','holdout') for n in
           ['factory','ref_mu0.70_drag1.00_lag0',read(root/'frozen.json')['best_ref']]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(audit,cases))
    save_csv(root/'contacts'/'support.csv',rows)
