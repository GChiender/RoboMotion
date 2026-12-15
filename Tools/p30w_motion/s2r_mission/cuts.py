"""Post hoc, not another selection on the held-out cohort."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from . import missions as r,controller as c,audit
from .branch import m,g,csv_out,require
SITES=['P06','P11','P19','P31','P46']
ARMS=['first','later']

def run(job):
    o,root,maps,model,period,s,kind=job
    dest=root/kind
    base=c.Terminal
    class Mask(base):
        count=0
        def tick(self,x,y,theta,goal,h,raw,permit):
            super().tick(x,y,theta,goal,h,raw,permit)
            if self.decision and self.action:
                self.count+=1
                if (self.count==1)!=(kind=='first'):self.action=0
            return c.adjust(raw,c.components(x,y,theta,goal,h)[0],self.action,permit)
    with patch.object(c,'Terminal',Mask):
        res=r.run((dest,o/'视觉/本台图像时序01',model,s,'sr9','policy'))
        values=audit.single((dest,o/'视觉/停车定位01',maps,o/'视觉/本台图像时序01',model,period,s,'sr9','policy'))
    summary=values[0]
    summary.update(path=summary['path'].replace('闭环/policy','干预截断/'+kind+'/policy'),kind=kind)
    require(m.sha(o/summary['path'])==summary['trace'],'proof')
    return res,summary

def main(o,src,out,n):
    maps,model,meta=r.inputs(o,src/'训练')
    out.mkdir()
    jobs=[(s,k) for k in ARMS for s in SITES]
    m.write(out/'冻结.json',dict(previous=m.sha(src/'闭环/运行.json'),source=m.sha(Path(__file__)),code=r.files(),
        plan=m.sha(r.HERE.with_name('cuts.md')),jobs=jobs,policy=r.POLICY))
    for k in ARMS:
        p=out/k/'policy/45/normal/normal/bounded'
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(run,[(o,out,maps,model,meta['noise_ticks'],s,k) for s,k in jobs]))
    m.write(out/'运行.json',[a for a,b in rows])
    csv_out(out/'截断.csv',[b for a,b in rows])
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
