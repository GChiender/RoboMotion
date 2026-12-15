"""Recheck yaw stimulus and reference availability independently of the injector."""
from .patrol import *
import numpy as np
from s2r_mapshift import score
from collections import Counter
def signals(t,trigger,mode,bias):
    age=t-trigger
    offset=np.where((age>=0)&(age<1800),np.deg2rad(bias)*np.minimum(1.,age/1000.),0.)
    anchor=(t%100==0)&(t>=-3000)&((age<0)|(mode!='blind'))
    return offset,anchor
def trial(job):
    root,row=job
    site,arm,mode,bias,entry=row
    base=root/arm
    path=base/(site+'_'+mode)
    data=json.loads((path/'log.json').read_text())
    trig=data['trigger']
    require(type(trig)==int,'trigger')
    with np.load(path/'trace.npz',allow_pickle=False) as z:
        obs,x=z['sensors'],z['state']
        t=obs[:,0]
        off,mask=signals(t,trig,mode,bias)
        require(np.max(abs(obs[:,3]-x[1:,-1]-off))<.0000051 and np.max(abs(obs[:,1:3]-x[1:,:2]))<.00000051,'perturbation')
        require(np.array_equal(obs[:,8]!=-9999,mask) and np.array_equal(obs[mask,8],t[mask]-100),'availability')
        ref=x[((obs[mask,8]+3200)//20).astype(int)]
        require(np.max(abs(obs[mask,9:11]-ref[:,:2]))<.005001 and np.max(abs(obs[mask,11]-ref[:,-1]))<.00051,'reference')
        require(abs(np.max(abs(off))-np.deg2rad(abs(bias)))<1e-9,'duration')
        expired=t[(abs(off)>np.deg2rad(1.5)) & (t<data['stop'].get('request',data['ms']))]
    sets=score.one((base,site,mode,entry))
    for rr in sets[1:]:
        for r in rr:r.update(arm=arm,bias=bias)
    stat=sets[0]
    stat.update(arm=arm,bias=bias,lookback_ms=len(expired)*20,sign_sha=sha(path/'sign.npz'))
    return sets

def run(root,dest,n):
    require(stamp()==json.loads((root/'计划.json').read_text()),'plan')
    dest.mkdir()
    with ProcessPoolExecutor(n) as pool:
        allrows=list(pool.map(trial,[(root,row) for row in panel()]))
    rows=[x[0] for x in allrows]
    score.dump(dest/'工单.csv',rows)
    for i,name in enumerate(('回执','读牌','轨迹','逐轴','停车'),1):
        score.dump(dest/(name+'.csv'),[r for g in allrows for r in g[i]])
    summaries=[]
    for arm in ('light','plus','minus','lost'):
        rr=[r for r in rows if r['arm']==arm]
        stats=dict(arm=arm,total=len(rr),lower_m=min(r['lower_m'] for r in rr),
            max_wait_ms=max(r['lookback_ms'] for r in rr),median_wait_ms=np.median([r['lookback_ms'] for r in rr]),
            stops=sum(r['request'] is not None for r in rr),resumes=sum(bool(r['resume'] and r['resume']>0) for r in rr),
            complete=sum(r['outcome']=='complete' for r in rr),**{k:sum(x[k] for x in rr) for k in
            ('visits','ticks','verified','settled','contact','invalid','authorized')})
        print(stats,flush=True);summaries.append(stats)
    score.dump(dest/'分组.csv',summaries)
if __name__=='__main__':run(HERE/'航向',Path(sys.argv[1]),int(sys.argv[2]))
