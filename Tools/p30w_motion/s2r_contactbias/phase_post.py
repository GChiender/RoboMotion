"""Retrospective only. Match measured geometry proxy to the simulation's force bins."""
import sys
from pathlib import Path
import numpy as np

def relation(z,f,limit=0):
    if not np.isfinite([z,f,limit]).all() or limit<0:raise ValueError('finite values')
    if abs(z)<5 or abs(f)<=limit:return 'unclear'
    return 'same' if z*f>0 else 'opposite'

def check(dest):
    from .phase_run import ref,read,dump,put,sha,cases,MS,held,mj,points,require
    from .phase_math import contrast
    from .phase_stats import seed
    cut=read(dest/'切点.csv')
    post={(seed(r),int(r['lo'])):float(r['sim_diag_N']) for r in read(dest/'分段.csv')
          if r['arm']=='gap120' and int(r['hi'])-int(r['lo'])==40}
    seen=[]
    for idx,(k,r,a,perm,clips,_) in enumerate(cases()):
        if idx==0:
            w=ref.plant.predict(k,r,a,set())[1]['world']
            d=mj.MjData(w.model)
            ids=ref.rec.sim.verify_model(w.model,ref.AXES)
        jt,j=r['send_ns'],r['q'][:,perm]
        it,imu=r['raw_imu_send_ns'],r['raw_imu']
        for row in cut:
            name,b=seed(row)
            if name not in {n for n,_ in clips}:continue
            ts=b+np.arange(96)*5*MS
            ii=held(it,np.arange(len(it)),ts,10*MS)
            stamps,restore=np.unique(it[ii],return_inverse=True)
            q=held(jt,j,stamps,4*MS)[restore]
            heights=[]
            for im,y in zip(imu[ii],q,strict=True):
                d.qpos[3:7]=im[[9,6,7,8]]/np.linalg.norm(im[6:10])
                d.qpos[w.qi]=y
                mj.mj_fwdPosition(w.model,d)
                heights.append(points(w.model,d,ids)[1][:,2]*1000.)
            diag=contrast(np.array(heights))
            require(abs(diag[0]-float(row['diag_mm']))<1.e-9,'start')
            for index,g in enumerate(diag.reshape(12,8)):
                lo=index*40
                f=post.pop((seed(row),lo))
                seen.append(dict(cohort=row['cohort'],clip=name,shift=row['shift'],seed_ns=b,lo=lo,
                    mean_mm=np.mean(g),sim_diag_N=f,start_mm=diag[0],real_vs_start=relation(g.mean(),diag[0]),
                    sim_vs_start=relation(diag[0],f),sim_vs_bin=relation(g.mean(),f),
                    strong=relation(g.mean(),f,50)))
    require(not post and len(seen)==12*len(cut),'coverage')
    dump(dest/'事后.csv',seen)
    put(dest/'事后.json',dict(rows=len(seen),source=sha(Path(__file__)),note=sha(Path(__file__).resolve().parents[3]/
        'unit_tests/task_p30w_s2r_contactbias/phase/后验.md')))
if __name__=='__main__':check(Path(sys.argv[1]))
