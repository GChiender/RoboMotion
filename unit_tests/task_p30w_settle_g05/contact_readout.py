"""Independent scoring of the existing no-slip observer in simulation, no contact inputs."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from core_v01.controller import LIMBS,FORE,REF,SIDE,WHEEL_RADIUS
from core_v03.odometry import rolling
from preflight import contract,frozen,World,bind
from measure import ROOT,tl,rows

WINDOWS={'entry':slice(0,18),'brake':slice(18,36),'tail':slice(36,111)}
CHANNELS=[f'closest_{k}' for k in LIMBS]+[f'normal_{k}' for k in LIMBS]+['vx_hat','vy_hat','vx_instant','vy_instant','vx','vy']

def predicted(omega,down,q,dq):
    if any(np.shape(a)!=(n,) or not np.isfinite(a).all()for a,n in ((omega,3),(down,3),(q,16),(dq,16)))or abs(np.linalg.norm(down)-1)>.001 or down[2]>-.65:
        raise ValueError('invalid delayed sensor')
    a,t,k=np.asarray(q)[:12].reshape(3,4)
    c,s=np.cos(a-REF),np.sin(a-REF)
    x=FORE*.3015-.32*(np.sin(t)+np.sin(t+k))
    y=SIDE*.21279
    z=-.32*(np.cos(t)+np.cos(t+k))
    gy=c*down[1]+s*down[2]
    # Furthest point in the gravity direction on a finite cylinder.
    projection=x*down[0]+(y*c-z*s+SIDE*.067)*down[1]+(y*s+z*c)*down[2]
    h=projection+WHEEL_RADIUS*np.sqrt(np.maximum(0.,1.-gy**2))+.0225*abs(gy)
    return h>=max(h)-1.e-12,rolling(omega,down,q,dq)

def telemetry(job):
    (i,c,mu),ref=job
    seq=contract.rep.plan(c)[0]
    coded=contract.shape(contract.source(c))
    np.testing.assert_array_equal(seq,coded)
    window=len(seq)+65-111
    log=[]
    class Witness(World):
        def step(self,command,mode='walk'):
            if self.tick//40>=window:
                # First form both observer outputs, then query force from the
                # last completed 0.5 ms solver step. No truth reaches the controller.
                mask,v=predicted(self.gyro,self.down,self.q_sample,self.dq_sample)
                d=self.data
                current=rolling(d.qvel[3:6],self.gravity(),d.qpos[self.qi],d.qvel[self.vi])
                rot=np.empty(9)
                mj.mju_quat2Mat(rot,d.qpos[3:7])
                truth=(rot.reshape(3,3).T @ d.qvel[:3])[:2]
                loaded=np.zeros(4)
                wrench=np.zeros(6)
                ids=contract.design.cd.map_geom(self.model)
                floor=self.model.geom('floor').id
                for j,con in enumerate(d.contact):
                    if con.efc_address<0:continue
                    a,b=con.geom
                    if floor not in (a,b):raise ValueError('unexpected collision')
                    idx=ids[a if b==floor else b][0]
                    mj.mj_contactForce(self.model,d,j,wrench)
                    loaded[idx]+=wrench[0]
                log.append(np.r_[mask,loaded,v,current,truth])
            return super().step(command,mode=mode)
    with bind(False):
        contract.design.World=Witness
        score,data=contract.run_ref(seq,c,mu,False)
        contract.design.World=World
        check,other=contract.run_ref(coded,c,mu,True)
    if check!=score:raise ValueError('zero residual score')
    h=sha256()
    for name,a in data.items():
        h.update(a.tobytes())
        b=other[name]
        if a.tobytes()!=b.tobytes():
            np.testing.assert_array_equal(a,b)
            if name!='obs' or not np.all(a[np.signbit(a)!=np.signbit(b)]==0.):
                raise ValueError('unexpected binary difference')
    signs=int((np.signbit(data['obs'])!=np.signbit(other['obs'])).sum())
    if (str(i)!=ref['case'] or str(mu)!=ref['mu'] or h.hexdigest()!=ref['trace_sha'] or len(log)!=111 or not np.isfinite(log).all()):
        raise ValueError(('diagnostic changed the plant or evidence is incomplete',i,mu,len(log),h.hexdigest(),ref['trace_sha']))
    return dict(case=i,mu=mu,sha=h.hexdigest(),obs_signed_zero=signs,seq_signed_zero=int((np.signbit(seq)!=np.signbit(coded)).sum())),np.stack(log)

def summarize(d):
    if d.ndim!=2 or d.shape[1]!=14 or not len(d)or not np.isfinite(d).all():raise ValueError('bad support record')
    guess=d[:,:4].astype(bool);loads=d[:,4:8];support=loads>0.
    if not guess.any(axis=1).all():raise ValueError('no selected wheel')
    y=d[:,12:14]
    err=d[:,8:10]-y
    exact=d[:,10:12]-y
    hit=(guess&support).any(axis=1)
    top=(guess&(loads==loads.max(axis=1)[:,None])&support).any(axis=1)
    no=~support.any(axis=1)
    return dict(ticks=len(d),no_support=int(no.sum()),missed_while_loaded=int((~hit&~no).sum()),
        selected_loaded=int(hit.sum()),selected_most_loaded=int(top.sum()),detected_all=int((guess==support).all(axis=1).sum()),
        mean_contact_count=float(support.sum(1).mean()),vx_rmse=float(np.sqrt((err[:,0]**2).mean())),vy_rmse=float(np.sqrt((err[:,1]**2).mean())),
        vx_now_rmse=float(np.sqrt((exact[:,0]**2).mean())),vy_now_rmse=float(np.sqrt((exact[:,1]**2).mean())),
        planar_p95=float(np.quantile(np.linalg.norm(err,axis=1),.95)),max_normal=float(loads.max()))

def tabulate(info,blocks):
    out=[]
    for mu in (.5,.7,.9):
        chosen=[j for j,a in enumerate(info)if float(a['mu'])==mu]
        if len(chosen)!=200:raise ValueError('surface coverage')
        for label,s in WINDOWS.items():out.append(dict(mu=mu,window=label,**summarize(blocks[chosen,s,:].reshape(-1,14))))
    return out

def main(folder,workers):
    ref=rows(ROOT/'verified/preflight/mid.csv')
    folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(workers)as pool:
        pairs=list(pool.map(telemetry,zip(frozen(),ref,strict=True)))
    info,logs=zip(*pairs)
    blocks=np.stack(logs)
    np.savez_compressed(folder/'witness.npz',values=blocks,fields=CHANNELS,ticks=np.arange(-18,93))
    tl.table(folder/'profiles.csv',list(info))
    table=tabulate(info,blocks)
    tl.table(folder/'summary.csv',table)
    for r in table:
        if r['window']=='brake':print(r)
if __name__=='__main__':main(ROOT/sys.argv[1],int(sys.argv[2]))
