"""Reconstruct delayed sensing, image content and actual actuator targets from recorded arrays."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,numpy as np
from s2r_still import rating as check
from s2r_still.measures import residual
from s2r_still.rating import grade,coast_data,scene,csv_out,read
from . import run,hold
from .rooms import load,write,sha,require

def ledger(group,root):
    spec=run.plan(group)
    evidence=load(root/'回执.json')
    require(spec==load(root/'设计.json') and spec['jobs']==[r['episode'] for r in evidence],'ledger')
    return spec,evidence

def assess(job):
    root,spec,item=job
    g=root.name
    b,s,k=item['episode'][:3]
    m=spec['cases'][b]['cfg']['maps'][s]
    folder=root/b/'medium'/k/'lookout'
    p,=folder.rglob(s+'_sr9_flat_clean/trace.npz')
    sd=folder/(s+'-stand.npz')
    require(sha(sd)==item['stand'] and item['solids']==4+len(m['boxes']),'model/legs')
    stats={}
    with np.load(sd) as stages,np.load(p) as z:
        cmd=z['command'];ob=z['observations']
        require(np.isfinite(ob).all() and np.array_equal(stages['target'][160:],z['mit'][:,:12,0]),'MIT')
        def reconstruct(*args):
            return check.reconstruct('combined',stages,cmd,ob,stats,*args)
        def audit_load(path):
            if path==run.base.upstream.HERE/'场景.json':return load(run.EVENTS)
            return load(path)
        with patch.object(grade.audit.old,"audit_graph",hold.audit_graph),patch.object(grade,"load",audit_load),patch.object(grade,'scene',scene),patch.object(coast_data,'reconstruct',reconstruct):
            row,votes=grade.score(job)
        require(p==root.parent/row['source'] and row['site']==s and 'hip_ticks' in stats,'source')
        row.update(**stats,stand=item['stand'],solids=item['solids'],after_peak=None,after_mm=None,after_bins=None)
        if g=='后向' and row['quiet_ms'] is not None and row['restart_ms'] is not None:
            a,b=int(row['seen_ms'])//20,int(row['restart_ms'])//20
            xy=np.vstack((z['warm'][-1,:2],z['plant'][:,:2]))
            with np.load(p.parent.parent/'hold.npz') as f:
                val=residual(xy,f['peak_xy'][160:],f['peak_spin'][160:],a,b)
            require(val['quiet_ms']==row['quiet_ms'],'quiet time')
            row.update(after_peak=float(val['after_peak']),after_mm=float(val['shift_mm']),after_bins=int(val['bins']))
        print(g,s,row['reason'],row['qualified'],row['unknown'],row['panels'],flush=True)
        return row,votes

def evaluate(root,out,n):
    g=root.name
    spec,rec=ledger(g,root)
    scene.compile_rays()
    with ProcessPoolExecutor(n) as pool:result=list(pool.map(assess,[(root,spec,r) for r in rec]))
    rows=[r for r,_ in result];votes=[v for _,ls in result for v in ls]
    out.mkdir(exist_ok=True)
    hashes={}
    for key,items in [(g,rows),(g+'签收',votes)]:
        path=out/(key+'.csv')
        csv_out(path,items)
        hashes[path.name]=sha(path)
    write(out/(g+'.json'),dict(group=g,files=hashes,device=False,missions=len(rows),
        receipt=sha(root/'回执.json'),design=sha(root/'设计.json'),frames=sum(r['frames'] for r in rows)))
    print('MATCH',g,len(rows),len(votes),sum(r['qualified'] for r in rows),flush=True)

if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
