"""Post-hoc cross-check for the legacy hip reference in the URDF-derived fixture."""
from pathlib import Path
import sys,copy,json
import numpy as np
from s2r_watch.fit_support import static_rows,a_rows,static,frame,p,e,mj,require,loadcsv

def main(o,raw,old,dest):
    w=p.s.world().world
    reference=w.model
    ids=[reference.joint(ax+'_hip_joint').qposadr[0]for ax in ('FL','RL','FR','RR')]
    require((reference.qpos0[ids]!=0).all(),'previous reference')
    m=copy.copy(reference)
    m.qpos0[ids]=0
    mj.mj_setConst(m,mj.MjData(m))
    fixed,disabled=static.Geometry(reference),static.Geometry(m)
    rows=loadcsv(dest/'板时轮底.csv')
    group={}
    def histories():
        for name in ('dev','review'):yield from static_rows(o,raw,old,fixed,name)
        yield from a_rows(o,old,fixed,json.loads((dest/'静态映射.json').read_text())['urdf'])
    for row,(key,(v,h,_,_),x,_) in zip(rows,histories(),strict=True):
        require(all(row[z]==str(key[z]) for z in ('ns','group','case','phase')),'timestamp')
        if key['group']in ('cross','A')and (float(row['force_min_N'])<35 or float(row['other_min_mm'])<=0):continue
        original=float(row['observed_mm'])
        require(abs(original-1000*(v@h))<1.e-9,'original')
        vf,hf,_,_=frame(disabled,x[:,0])
        group.setdefault((row['group'],row['case'],row['phase']),[]).append((original,1000*(vf@hf)))
    results=[]
    for (source,case,phase),pairs in sorted(group.items()):
        x=np.asarray(pairs)
        results.append(dict(group=source,case=case,phase=phase,n=len(pairs),original_mm=x[:,0].mean(),
            empty_hip_mm=x[:,1].mean(),delta_mm=(x[:,1]-x[:,0]).mean()))
    e.table(dest/'髋轴复核.csv',results)
    e.write(dest/'髋轴复核.json',dict(code=e.sha(Path(__file__)),hip_rad=reference.qpos0[ids].tolist(),
          order=['FL','RL','FR','RR'],source=e.sha(dest/'板时轮底.csv'),file=e.sha(dest/'髋轴复核.csv')))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
