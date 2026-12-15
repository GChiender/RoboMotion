"""Independently drop future rows, replay in reverse order, then verify summary scores."""
from s2r_drift.torque_run import *
def task(job):
    inputs,folder,r=job
    raw,b=s.state.source(inputs,r['source'])
    path=folder/r['file']
    assert sha(path)==r['sha256']
    with np.load(path)as f:z=dict(f)
    pars=[tuple([*p[:4],int(p[4]),p[5]]) for p in z['params']]
    order=[list(raw['joint_names']).index(k)for k in z['axes']]
    resets=[s.Reset()for _ in pars]
    count=0
    for i in reversed(range(len(z['start']))):
        at=int(z['start'][i])
        d={}
        for k in ['state','imu','target','cmd']:
            t=k+'_board_ns'
            use=raw[t]<at
            d[t]=raw[t][use].copy()
            d[k]=raw[k][use].copy()
        _,_,out=closed(d,at,int(b['edges'][0,0]),order,int(b['board'].searchsorted(at)),resets,pars)
        for k,x in out.items():np.testing.assert_array_equal(x,z[k][i])
        for j,(reset,p) in enumerate(zip(resets,pars)):
            m=reset.last.world.model
            for name in z['axes'][-4:]:
                ix=m.joint(name).dofadr[0]
                g=m.actuator('motor_'+name).gainprm[0]
                np.testing.assert_allclose([g,m.dof_armature[ix],m.dof_damping[ix],m.dof_frictionloss[ix]],p[:4])
        count+=len(pars)
    print(path,count,flush=True)
    return count

if __name__=='__main__':
    *inputs,root=map(Path,sys.argv[1:])
    jobs=[(tuple(inputs),root/stage,r)for stage in ('开发','复验')for r in read(root/stage/'轨迹.csv')]
    with ProcessPoolExecutor(max_workers=3)as pool:assert sum(pool.map(task,jobs))==3300
    entries=defaultdict(list)
    for inputs,folder,r in jobs:
        with np.load(folder/r['file'])as z:
            for mode in ('sim','replay'):
                w=z[mode][:,:,1:,38:42]-z['truth'][:,None,:,12:,1]
                entries[r['source'],mode].append(w**2)
    ref={k:np.sqrt(np.concatenate(x).mean((0,3))) for k,x in entries.items()}
    rows=read(root/'分组.csv')
    err=[]
    for r in rows:
        y=ref[r['source'],r['run']][NAMES.index(r['model']),int(r['ms'])//20-1]
        err.append(abs(y-float(r['v'])))
    print('recomputed',len(rows),max(err))
    assert max(err)<1e-12
