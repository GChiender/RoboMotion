"""Post-hoc rim velocity differences free of unknown horizontal translation."""
from pathlib import Path
import sys,json
from .axle_roll import q,p,NEED,e,np
from .axle_rank import verify
from s2r_reserve import rr_rim
from s2r_reserve.rr_roll import g,mj

def pair(w,d,names,other):
    NEED(other in (0,3),'wheel pair')
    m=w.model
    _,xy=rr_rim.kin(w,d,names)
    f=g.matrix(d.qpos[3:7])[:2,0]
    NEED(np.linalg.norm(f)>.9,'body pitch')
    f=f/np.linalg.norm(f)
    J=np.zeros(m.nv)
    jac=np.empty((3,m.nv))
    for i,sign in [(2,1),(other,-1)]:
        j=m.geom(names[12+i][:2]+'_foot_0').id
        a=d.geom_xmat[j].reshape(3,3)[:,2]
        z=np.array([0.,0.,1.])-a[2]*a
        point=d.geom_xpos[j]-m.geom_size[j,0]*z/np.linalg.norm(z)
        mj.mj_jac(m,d,jac,None,point,m.geom_bodyid[j])
        J+=sign*(f@jac[:2])
    terms=J*d.qvel
    parts=np.array([f@(xy[2]-xy[other]),terms[3:6].sum(),terms[w.vi[:12]].sum(),terms[w.vi[12:]].sum()])
    NEED(np.max(abs(J[:3]))<1.e-9 and abs(parts[0]-parts[1:].sum())<1.e-9,'composition')
    return parts

def trace(w,z,src):
    par=z['par'];names=z['axes']
    B,S=g.rotate(par[:2]),g.rotate(par[4:])
    d=mj.MjData(w.model)
    for item in src:
        d.qpos[3:7],d.qvel[3:6]=g.mo(item[:4]/np.linalg.norm(item[:4]),item[4:7],B,S,False)
        d.qpos[w.qi]=item[7:23]
        d.qvel[w.vi]=item[23:39]
        mj.mj_fwdPosition(w.model,d)
        yield np.array([pair(w,d,names,i)for i in (0,3)])

def run(out):
    modes=verify(out)
    w=p.s.world().world
    rows=[];totals=[]
    for group,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        for k in cases:
            folder=out/group
            with np.load(folder/(k+'_measured.npz'))as r:
                t=r['imu_ns'];tj=r['state_ns']
                ok=(t>=tj[0])&(t<=tj[-1]);t=t[ok]
                a=r['imu'][ok];x=r['state']
                src=np.c_[a[:,[9,6,7,8]],a[:,3:6],g.sample(tj,np.c_[x[:,:,0],x[:,:,1]],t)]
            for suffix in ('','_given'):
                with np.load(folder/(k+suffix+'.npz')) as z:
                    actual=np.array(list(trace(w,z,src)))
                    for mode in modes:
                        name=mode+suffix
                        pred=np.array(list(trace(w,z,g.sample(p.td,z[name+'_dense'][:,3:42],t))))
                        for j,other in enumerate(('FL','RR')):
                            key=dict(group=group,case=k,mode=name,reference=other)
                            for n,target in enumerate(('total','body','leg','wheel')):
                                x=actual[:,j,n]
                                y=pred[:,j,n]
                                common=dict(**key,term=target)
                                for stamp,a0,b0 in zip(t,x,y):
                                    rows.append(dict(**common,ms=stamp/q.MS,real_mps=a0,sim_mps=b0))
                                for l,u in [(20,40),(50,80),(0,200)]:
                                    ix=(t>l*q.MS)&(t<=u*q.MS)
                                    totals.append(dict(**common,left_ms=l,right_ms=u,count=sum(ix),
                                         real_mps=x[ix].mean(),sim_mps=y[ix].mean(),diff_mps=(y[ix]-x[ix]).mean(),
                                         rmse_mps=np.sqrt(np.mean((y[ix]-x[ix])**2))))
    e.table(out/'轮缘明细.csv',rows)
    e.table(out/'轮缘分解.csv',totals)
    e.write(out/'事后.json',dict(source=e.sha(out/'核验.json'),detail=e.sha(out/'轮缘明细.csv'),
          summary=e.sha(out/'轮缘分解.csv'),script=e.sha(Path(__file__)),rr_rim=e.sha(Path(rr_rim.__file__)),
          plan=e.sha(Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_impact/axle/post.md'),rows=len(rows)))
    print(len(rows),len(totals))

if __name__=='__main__':run(Path(sys.argv[1]))
