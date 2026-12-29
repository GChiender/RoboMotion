"""Compare two causal time alignments against withheld solver outputs. Observer only."""
import sys
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from contact_readout import predicted,World,bind,contract,ROOT,tl,rows,frozen,tabulate

def align(omega,down,q,dq,kind):
    if kind not in ('joint_time','current'):raise ValueError('unknown causal observation time')
    age=.003 if kind=='joint_time' else .005
    speed=np.linalg.norm(omega)
    a=speed*age
    w=np.cross(down,omega)
    # Rotate measured gravity to the joint sample time or decision time
    # assuming body rate is constant. Never extrapolate the measured rate.
    g=down+age*np.sinc(a/np.pi)*w+.5*age**2*np.sinc(.5*a/np.pi)**2*np.cross(w,omega)
    return omega,g,q if kind=='joint_time' else q+.002*dq,dq

def sense(job):
    (i,c,mu),row=job
    seq=contract.rep.plan(c)[0]
    start=len(seq)+65-111
    window=[]
    class Logger(World):
        def step(self,command,mode='walk'):
            if self.tick//40>=start:
                window.append(np.concatenate([self.gyro,self.down,self.q_sample,self.dq_sample]))
            return super().step(command,mode)
    with bind(False):
        contract.design.World=Logger
        _,d=contract.run_ref(seq,c,mu,False)
    h=sha256()
    for part in d.values():h.update(part.tobytes())
    if h.hexdigest()!=row['sha']or i!=int(row['case'])or mu!=float(row['mu']):raise ValueError('not paired')
    return np.stack(window)

def shadow(d):
    curves=[]
    for row in d:
        o,g,q,dq=np.split(row,[3,6,22])
        values=[]
        for state in [(o,g,q,dq),align(o,g,q,dq,'joint_time'),align(o,g,q,dq,'current')]:
            wheels,vel=predicted(*state)
            values.append(np.r_[wheels,vel])
        curves.append(values)
    return np.asarray(curves)

def run(out,workers,source):
    info=rows(source/'profiles.csv')
    with np.load(source/'witness.npz',allow_pickle=False)as f:ref=f['values']
    if (out/'lag.npz').exists():raise FileExistsError('preserve existing readout')
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers)as pool:
        sensors=np.stack(list(pool.map(sense,zip(frozen(),info,strict=True))))
        if sensors.shape!=(600,111,38):raise ValueError('sensor coverage')
        results=np.stack(list(pool.map(shadow,sensors)))
    audit=[]
    for j,mode in enumerate(('original','joint_time','current')):
        scores=ref.copy()
        scores[:,:,:4]=results[:,:,j,:4];scores[:,:,8:10]=results[:,:,j,4:]
        if not j:np.testing.assert_array_equal(scores,ref)
        audit.extend([dict(mode=mode,**r)for r in tabulate(info,scores)])
    np.savez_compressed(out/'lag.npz',samples=sensors,observer=results)
    tl.table(out/'lag.csv',audit)
    for r in audit:
        if r['window']=='brake':print(r['mode'],r['mu'],r['selected_loaded'],r['selected_most_loaded'],round(r['vx_rmse'],5),round(r['vy_rmse'],5))
if __name__=='__main__':
    path=ROOT/sys.argv[1]
    run(path,int(sys.argv[2]),path)
