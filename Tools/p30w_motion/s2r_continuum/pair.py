"""Compare trajectories from two independently simulated deliveries separated by one ns."""
from pathlib import Path
import json,sys,numpy as np
from .core import read,save,require,sha
from .clock import trace
from .delay import BOUND
from s2r_headstart.contrast import prefix

def compare(base,dest):
    def records(arm):
        rows=read(base/('评估'+arm)/'执行.csv')
        require(len(rows)==32,'missing simulations')
        return {r['site']:r for r in rows}
    a=records('edge');b=records('over')
    require(len(a)==32 and a.keys()==b.keys(),'sites')
    def tape(arm,r):
        f=base/('实跑'+arm)/'试验/pauseC/4/ok'/r['site']/r['source']
        require(sha(f)==r['trace'],'trajectory')
        return f
    u,v=next((x,y) for x,y in zip(trace('edge'),trace('over'),strict=True) if x['commit_ns']!=y['commit_ns'])
    require(u['seq']==v['seq']==2755 and u['commit_ns']==u['deadline_ns']==BOUND and
          v['commit_ns']==v['deadline_ns']+1==BOUND+1 and v['use_ns']==u['use_ns']+20000000,'timing')
    summary=[]
    for s,r in a.items():
        w=b[s]
        require(w['shape_sha256']==r['shape_sha256'] and w['route_sha']==r['route_sha'],'geometries')
        left=tape('edge',r);right=tape('over',w)
        cut=BOUND//20000000
        with np.load(left) as good,np.load(right) as bad:
            require(np.array_equal(good['warm'],bad['warm']),'init')
            first={}
            for k in ['plant','command','requested','mit','observations']:
                x,y=good[k],bad[k]
                prefix(x,y,cut)
                n=min(len(x),len(y))
                diff=np.flatnonzero((x[:n]!=y[:n]).reshape(n,-1).any(axis=1))
                first['first_'+k]=int(diff[0]*20+20) if diff.size else None
            require(not np.any(bad['requested'][cut:]),'continued after stop')
        require(int(w['fault_ms'])==184000 and w['reason']=='image_deadline' and w['revoked']=='1' and w['qualified']=='0','stop')
        snapshots=int(w['visits'])+int(w['pending_capture'])
        for j in range(1,1+snapshots):
            require(sha(left.with_name('station%d.png'%j))==sha(right.with_name('station%d.png'%j)),'unpaired photo')
        summary.append(dict(site=s,source_pair=u['seq'],previous_ns=u['previous_ns'],before=u['commit_ns'],
            after=v['commit_ns'],on_time=u['use_ns'],one_late=v['use_ns'],same_ms=cut*20,**first,normal=r['reason'],
            approved=int(w['visits']),pending=int(w['pending_capture']),not_taken=3-snapshots,stopped=w['quiet_ms'],
            zero=w['zero_ms'],travel=w['travel_mm'],yaw=w['yaw_deg'],fault=w['fault_ms'],revoked=w['revoked'],
            commanded=int(any(abs(float(w[k]))>1e-6 for k in ['pre_vx','pre_vy','pre_wz']))))
    save(dest,summary)
    print({k:sum(int(r[k]) for r in summary) for k in ('approved','pending','not_taken','commanded','revoked')})
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
