"""Audit the entire C and D request windows after freezing the 4 s calibration."""
from pathlib import Path
import sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from . import phase
from .extension import choice
from .plant import require,engine,BASE,FIT,MS,np,real,save,sha,load
from s2r_contact.policy_closed import cycle

def replay(job):
    key,config=job
    result=engine(key,BASE,0,False)
    a,r,p,z,log,_=result
    times=z['tick']
    t=r['raw_target_send_ns'];v=r['raw_target']
    idx=int(t.searchsorted(times[0]-MS))+np.arange(len(times))*5
    sl=slice(idx[0]-1,idx[-1]+1)
    heart=v[sl,:,6]
    require(np.all(heart==heart[:,:1]) and np.all(np.diff(heart[:,0])%200==1) and
        np.max(np.diff(t[sl]))<=4*MS and np.min(times-t[idx-1])>MS,'missing MIT')
    fired=np.flatnonzero(cycle(z['shaped'])[1])
    require(np.all(np.diff(idx)==5) and len(fired)>0 and max(abs(times-t[idx]))<1_500_000,'pairing')
    log.update(fired=fired,actual=v[idx][:,p,:6])
    # For the few exceptional slots, an ordinal pair takes precedence over a
    # query based on the expected phase. Reject rather than expose current data.
    orig=phase.previous
    def latest(values,queries,*args,**kwargs):
        if values is t:
            require(np.array_equal(queries,times[fired]),'time')
            return idx[fired]-1
        return orig(values,queries,*args,**kwargs)
    with patch.object(phase,'engine',lambda *a:result),patch.object(phase,'previous',latest):
        rows,raw=phase.stream(key,[phase.REF,config])
    series=[];combined=[]
    for r0 in rows:
        group=[x for x in raw if x['imu_us']==r0['imu_us']]
        require(len(group)==r0['n'] and sum(x['hit'] for x in group)==r0['hits'],'hits')
        for j,x in enumerate(group):
            target=x['paired'];now=x['tick']
            assert target==t[idx[fired[j]]]
            x.update(strict=int(max(x['imu'],x['joint'],x['previous'])<min(now,target)),jitter_ns=target-now,
                     offset=int(abs(target-now)>MS//2),walk=int(z['walk'][fired[j]]))
        valid=[x for x in group if x['strict']]
        series.extend(group)
        combined.append(dict(**r0,strict_n=len(valid),strict_hits=sum(x['hit'] for x in valid),
            offsets=sum(x['offset'] for x in group),max_jitter=max(abs(x['jitter_ns']) for x in group),
            strict_walk=sum(x['walk'] for x in valid),strict_walk_hits=sum(x['walk']*x['hit'] for x in valid),
            state=real.fingerprint(z['history']),steps=len(z['history'])))
    return combined,series

def main(root):
    config=choice(root)
    with ProcessPoolExecutor(6) as pool:
        pairs=list(pool.map(replay,[(k,config) for k in (*FIT,'D12')]))
    out=root/'整段';out.mkdir()
    rows=[r for a,_ in pairs for r in a]
    for row in rows:
        ref=root/('迁移' if row['clip']=='D12' else '标定')/'试验.csv'
        control,=[x for x in real.load_rows(ref) if x['clip']==row['clip'] and float(x['joint'])==2 and float(x['imu'])==5]
        require(control['history']==row['state'],'different simulation')
    save(out,'条件',rows)
    save(out,'更新',[x for _,series in pairs for x in series])
    print([(r['clip'],r['strict_hits'],r['strict_n'],r['offsets']) for r in rows])
if __name__=='__main__':main(Path(sys.argv[1]))
