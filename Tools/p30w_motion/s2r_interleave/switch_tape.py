"""Reproduce full D12, not short independent restarts. Only local CPU."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from .plane_run import drive
from s2r_crossdepth.phase_run import split
from s2r_support.plant import base,sample,pose,require,real,AXES,STEP,MS,sha,raw
PLANE=real.ROOT/'unit_tests/task_p30w_s2r_interleave/plane'
PIN='085584b1d140a1a02637b9c803696fb70b3d7a0b95233f0355bf6e6dc64abe57'
MODES=('base','radius','calf')

def validate():
    manifest=PLANE/'SHA256SUMS'
    require(sha(manifest)==PIN and sha(raw.URDF)==raw.SHA,'study/URDF lock')
    for line in manifest.read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha(real.ROOT/name)==h,'parent changed')

def run(job):
    mode,dest=job
    fit=next(r for r in real.load_rows(PLANE/'正式/标定.csv') if r['train']=='C' and float(r['side'])==1.)
    par={k:float(fit[k]) for k in ('calf_mrad','radius_mm')}
    ref=next(r for r in real.load_rows(PLANE/'正式/连续.csv') if r['clip']=='D12' and r['change']==mode)
    key,r,a,parts=split(None)
    z,state,seed,marks=drive(key,mode,False,par,r,a)
    history=z['history']
    require(real.fingerprint(history)==ref['state_sha'] and real.fingerprint(z['mit'])==ref['mit_sha']
            and real.fingerprint(a['cmd']['cmd_board_ns'],a['cmd']['cmd'])==ref['command'],'identical trajectory')
    p=base.order(r['joint_names'],AXES)
    start=a['t'][0]
    grid=start+np.arange(len(history))*STEP
    end=grid[-1]+STEP
    def window(k,age):
        t=r[k]
        h=slice(*t.searchsorted([start,end]))
        require(np.diff(t[h]).max()<age*MS,'gap')
        return t[h],h
    jt,j=window('send_ns',4)
    it,i=window('raw_imu_send_ns',10)
    mt,m=window('raw_target_send_ns',4)
    imu=r['raw_imu'][i]
    sx=sample(grid,history,it,STEP)
    wy,sy,tilt=pose(it,imu,sx)
    mean=real.rms
    require(abs((sy-wy)[-1]-float(ref['end_deg']))<1e-9,'yaw')
    require(abs(mean(sx[:,9]-imu[:,5])-float(ref['rate']))<1.e-9,'gyro')
    true=r['dq'][j][:,p[12:]]
    sim=sample(grid,history,jt,STEP)[:,38:42]
    require(abs(mean(sim-true)-float(ref['wheel']))<1.e-9,'wheel')
    full_t=r['raw_target_send_ns']
    raw_u=r['raw_target'][:,p,:6]
    # Include the same previous publication as the 0.5 ms integration.
    prev=marks[0][2]
    u_t=np.r_[z['tick'][0]-10*MS,z['tick']]
    u=np.concatenate([prev[None],z['mit']])
    require((np.diff(u_t)>0).all() and not raw_u[m,12:,3].any() and not u[:,12:,3].any(),'drive type')
    target=sample(u_t,u,mt,25*MS)
    curr=sample(full_t,raw_u,jt,4*MS)
    pred=sample(u_t,u,jt,25*MS)
    print(mode,'start',start,'end',end,'first tick',z['tick'][0]-start,'last',end-z['tick'][-1],
          'raw',raw_u[m].shape,'target',target.shape,'published',len(full_t),flush=True)
    times=r['cmd_t']
    idx=slice(times.searchsorted(start)-1,times.searchsorted(end))
    np.savez(dest/(mode+'.npz'),start=start,end=end,
      parts=np.array([[l,h] for _,l,h in parts]),ct=times[idx],cmd=r['cmd'][idx],
      it=it,obs=wy,model=sy,tilt=tilt,q=imu[:,6:10],sq=sx[:,[4,5,6,3]],g=imu[:,3:6],sg=sx[:,7:10],
      jt=jt,v=true,sv=sim,desired=curr[:,12:,1],sdesired=pred[:,12:,1],
      mt=mt,raw=raw_u[m],mit=target,mt_age=mt-u_t[np.searchsorted(u_t,mt,'right')-1])
def create(dest):
    validate()
    dest.mkdir()
    with ProcessPoolExecutor(3) as pool:list(pool.map(run,[(k,dest) for k in MODES]))
if __name__=='__main__':create(Path(sys.argv[1]))
