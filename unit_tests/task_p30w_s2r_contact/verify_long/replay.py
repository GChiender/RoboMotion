"""Reintegrate exact selected MIT records and time first critical tilt on native physics ticks."""
from pathlib import Path
import sys,json,csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_contact import tune,history
from s2r_contact.body import D

base,raw,old,dest=map(Path,sys.argv[1:])
meta=json.loads((base/'转向输入/inputs.json').read_text())['data']
config=json.loads((base/'整段核验/plan.json').read_text())['configs']
locked=json.loads((base/'整段辨识/frozen.json').read_text())
config['duration']=(locked['wheel'],locked['legs'])
R=np.load(base/'转向输入/D1L.npz')['R']
assert np.allclose(R.T@R,np.eye(3))
def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))

def replay(inp):
    src,r=inp
    name=r['name']
    a=int(r['anchor_ns'])
    if name.startswith('D'):
        v=dict(np.load(raw))
    else:
        v=history.convert(old/meta[name]['source'])[0]
    z=dict(np.load(src/r['file']))
    t=v['state_board_ns']; u=v['target_board_ns']; i=v['imu_board_ns']
    j=np.flatnonzero(t<=a-200000000)[-1]
    start,stop=t[j],z['ns'][-1]
    assert start==z['start_ns'][0]
    h=np.flatnonzero((i<=start)&(v['imu_host_mono_ns']<=v['state_host_mono_ns'][j]))[-1]
    assert i[h]<=start and i[h]==i[i.searchsorted(start-30000000)+z['initial_imu'][0]]
    s=v['state'][j]
    first=t.searchsorted(start)
    machine,par=tune.make(*config[r['key']])
    imu=v['imu'][h].copy()
    import mujoco as mj
    qR=np.empty(4)
    mj.mju_mat2Quat(qR,R.T.ravel())
    q=np.empty(4)
    mj.mju_mulQuat(q,imu[[9,6,7,8]],qR)
    imu[6:]=q[[1,2,3,0]]
    imu[3:6]=R@imu[3:6]
    init=dict(imu=imu,q=s[:,0],dq=s[:,1])
    usable=(u>start-20000000)&(u<=stop)
    sim=D.simulate(machine,start,stop,init,u[usable],v['target'][usable,:,:6],par)
    tx=sim['t_ns']
    assert (np.diff(tx)>0).all() and np.diff(tx).max()<=500000
    lag=D.parameter_arrays(par)[0]
    ids=sim['effective_command_index']
    assert ((u[usable][ids]+lag)<=tx[:,None]).all()
    q=sim['quat_xyzw']
    x,y,w,k=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    axis=np.c_[2*(x*w-k*y),2*(y*w+k*x),1.-2.*(x*x+y*y)]
    body=np.degrees(np.arccos(np.clip(axis[:,2],-1,1)))
    mounted=np.degrees(np.arccos(np.clip(axis@R[:,2],-1,1)))
    def tip(v):
        h=np.where(v>45)[0]
        return float((tx[h[0]]-a)/1e9) if len(h) else None
    got=tip(mounted)
    if r['tip_s']: assert abs(float(r['tip_s'])-got)<1e-9
    else: assert got is None
    assert abs(float(mounted.max())-float(r['peak_tilt']))<1e-8
    check=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)
    def interp(ns,k):
        return np.stack([np.interp(ns-start,tx-start,val) for val in sim[k].T],axis=1)
    check(z['base_xyz'],interp(z['ns'],'base_xyz'))
    qsim=interp(z['ns'],'q'); qsim[:,3::4]=interp(z['ns'],'dq')[:,3::4]
    state=v['state'][t.searchsorted(z['ns'])]
    ref=state[:,:,0].copy(); ref[:,3::4]=state[:,3::4,1]
    check(qsim-ref,z['q_or_v_error'])
    check(interp(z['imu_ns'],'gyro')@R-v['imu'][i.searchsorted(z['imu_ns']),3:6],z['gyro_error'])
    return dict(name=name,key=r['key'],steps=len(tx)-1,sensor_tip_s=got,body_tip_s=tip(body),
               sensor_peak_deg=float(mounted.max()),body_peak_deg=float(body.max()),
               start_ms=(a-start)/1e6,initial_imu_age_ms=(start-i[h])/1e6)

if __name__=='__main__':
    jobs=[(base/key,r) for key in ('整段核验','整段辨识') for r in read(base/key/'连续积分.csv')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        entries=[]
        for item in pool.map(replay,jobs):
            print(item,flush=True)
            entries.append(item)
    (dest/'replay.json').write_text(json.dumps(entries,indent=2))
