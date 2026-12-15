"""Retain the displacement guard, omit all differential effort. Offline comparison only."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_mission.branch import m,require,read,csv_out
from . import late,reserve,experiment
from .reserve import Reserve


class Straight(Reserve):
    def apply(self,cmd,q,v,mit):
        out=super().apply(cmd,q,v,mit)
        if self.stop is not None:
            # At acquisition the heading offset is at most 3 degrees; the spin trigger is 4.1.
            self.stop=(*self.stop[:3],False)
            require(not self.spin,'differential effort')
        return out


def replay(o):
    traces=[]
    for r in read(o/experiment.HISTORY/'核验/任务.csv'):
        if r['method']!='base' or r['model']!='sr9':continue
        f=o/r['path']
        require(m.sha(f)==r['trace'],'reference trace')
        with np.load(f.parent.parent/'monitor.npz') as mon:cap=mon['anchors'][80:,1].astype(bool)
        with np.load(f) as z:ob=z['observations'];u=z['command'];mit=z['mit']
        with np.load(f.parent.parent/'hold.npz') as h:clock=h['clock'][160:]
        times=np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2)
        zero=abs(u).max(axis=1)<=1.e-10
        require(len(ob)==len(clock)==len(cap) and np.array_equal(ob[:,0],clock[:,0]),'clock')
        flagged=zero&(np.max(abs(clock[:,1:5]),axis=1)>=12.49)
        j=np.arange(len(zero))
        expected=np.maximum.accumulate(np.where(flagged,j,-1))>np.maximum.accumulate(np.where(~zero,j,-1))
        require(np.array_equal(expected,cap),'range')
        excursion=0.;eligible=0
        for i,j in times:
            norm=np.linalg.norm(ob[i:j,2:4]-ob[i,2:4],axis=1)
            excursion=max(excursion,float(norm.max()))
            eligible+=int(np.any(norm>.035))
        # Non-clipped calls forward directly to the old controller. At clipped ticks the old
        # controller left wheel feedforwards zero. Validate actual candidate calls in those spans.
        if not eligible:
            require(not mit[cap,-4:,2].any(),'old force')
            for i,j in times:
                c=Straight('ramp')
                for a in range(i,j):
                    c.observe(*ob[a,2:5],(0.,0.),0.)
                    q=clock[a,1:5];v=clock[a,5:9]
                    y=c.apply(u[a],q,v,mit[a])
                    require(np.array_equal(y,mit[a]),'would change')
        traces.append(dict(site=r['site'],trace=r['trace'],ticks=len(ob),clipped=int(sum(cap)),episodes=len(times),
                    max_mm=excursion*1000,eligible=eligible,reuse=int(not eligible)))
    require(len({a['site'] for a in traces})==len(traces)==124,'sites')
    return traces


def one(job):
    o,dest,site,model,_,case=job
    with patch.object(reserve,'Reserve',Straight):
        return late.run((o,dest,site,model,'late',case))


def main(o,dest,count):
    maps,_,_,_,meta=late.t.inputs(o)
    traces=replay(o)
    # Run changed cases in full, plus the same stress controls.
    jobs=[(r['site'],'sr9','late','normal') for r in traces if not r['reuse']]
    jobs.sort(key=lambda j:(j[0] not in experiment.SITES,j[0]))
    jobs+=[j for j in late.grid(maps) if j[1]!='sr9' or j[3]!='normal']
    dest.mkdir()
    csv_out(dest/'筛选.csv',traces)
    m.write(dest/'地图.json',maps)
    for k,c in sorted(set((a,case) for s,d,a,case in jobs)):
        directory=late.paths(dest,c,k)
        (directory/'DW/ramp').mkdir(parents=True)
        m.write(directory/'地图.json',maps)
    m.write(dest/'计划.json',dict(schedules=jobs,source=m.sha(Path(__file__)),noise=meta['noise'],
                                controller=m.sha(Path(reserve.__file__)),simulation_only=True))
    with ProcessPoolExecutor(count) as pool:
        results=list(pool.map(one,[(o,dest,*j) for j in jobs]))
    m.write(dest/'完成.json',results)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
