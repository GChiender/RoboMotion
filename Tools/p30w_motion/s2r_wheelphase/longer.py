"""Separate cumulative and disjoint late windows for historical C and D actions."""
from .roll import *
from s2r_rebound.real_source import cases
from unittest.mock import patch

def starts(t,on,off):
    if np.any(np.diff(t)<=0):raise ValueError('clock')
    out=[]
    for b in range(on,off,600*MS):
        i=t.searchsorted(b)
        if i>=len(t) or t[i]+480*MS>=off:break
        if i<24:raise ValueError('short prefix')
        out.append(int(i))
    if not out:raise ValueError('no window')
    return out

def run_case(case):
    k,r,a,perm,rows,_=case
    z,state,_=ref.plant.predict(k,r,a,set())
    source=read(ref.OLD)
    require(digest(z['history'],z['mit'])==next(x['forecast'] for x in source if x['clip']==rows[0][0]),'baseline')
    w=state['world']
    ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt=r['send_ns'];j=np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2)
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    out=[];digest_list=[]
    for name,row in rows:
        on,off=map(int,[row['start_ns'],row['stop_ns']])
        for i in starts(it,on,off):
            b=int(it[i])
            for t,limit in ((jt,4),(tx,4),(it,10)):
                left,right=t.searchsorted([it[i-24]-8*MS,b+480*MS])
                require(0<left<right<len(t) and np.diff(t[left-1:right+1]).max()<=limit*MS,'gap')
            grid=b+np.arange(960)*STEP
            v,h,sig=material(w,ids,it[i-24:i+1],imu[i-24:i+1],jt,j)
            p=jt.searchsorted(b,'right')-1
            d,_=ref.dr.s.initialize(w,ids,imu[i],*j[p].T,1)
            np.testing.assert_allclose(v['four'],d.qvel[:3],atol=1e-10,rtol=0)
            raw=arm_tape('record',b,grid,tx,u,None,None)
            require(abs(np.diff(tx[tx.searchsorted(b)-1:tx.searchsorted(grid[-1])]).max())<=4*MS,'drop')
            for arm in ('four','gap120','smooth','pair120','zero'):
                x0=copy.copy(d)
                if arm!='four':
                    x0.qvel[:3]=v[arm]
                    mj.mj_forward(w.model,x0);x0.qacc_warmstart[:]=0.
                x,tau=replay(w,x0,raw)
                key=dict(session='D' if k=='D1' else 'C',clip=name,ms0=(b-on)/MS,seed_ns=b,arm=arm)
                digest_list.append(dict(**key,history=sig,command=digest(grid,raw),trace=digest(x,tau),vx=x0.qvel[0],vy=x0.qvel[1],vz=x0.qvel[2]))
                for skip,ends in [(0,(40,120,240,480)),(120,(120,)),(240,(240,))]:
                    with patch.object(ref,'PERIODS',ends):
                        out.extend(ref.compare(dict(**key,b_ns=b+skip*MS,skip=skip),jt,j,it,imu,grid,x))
    print(k,len(out),flush=True)
    return out,digest_list

def evaluate(dest,n):
    items=list(cases())
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:res=list(pool.map(run_case,items))
    dest.mkdir()
    for k,name in enumerate(('长窗','摘要')):
        dump(dest/(name+'.csv'),[r for part in res for r in part[k]])
    put(dest/'方案.json',dict(parent=PIN,hashes={p.name:sha(p) for p in [Path(__file__),HERE/'长窗.md',HERE/'物理/方案.json']}))
if __name__=='__main__':evaluate(Path(sys.argv[1]),int(sys.argv[2]))
