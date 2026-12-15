"""Paired trajectory and interruption evidence."""
import numpy as np
def prefix(x,y,cut):
    if not 0<cut<=min(len(x),len(y)) or not np.array_equal(x[:cut],y[:cut]) or not np.isfinite(x[:cut]).all():
        raise ValueError('causal prefix changed')
    return cut

def compare(base,dest):
    from .source import read,save,require,sha
    from .clock import trace
    def records(arm):
        return {x['site']:x for x in read(base/('评估'+arm)/'执行.csv')}
    a=records('ahead');b=records('stall')
    require(len(a)==32 and a.keys()==b.keys(),'paired sites')
    def tape(arm,r):
        f=base/('实跑'+arm)/'试验/pauseC/4/ok'/r['site']/r['source']
        require(sha(f)==r['trace'],'trajectory source')
        return np.load(f)
    pair=next((u,v) for u,v in zip(trace('ahead'),trace('stall'),strict=True) if u['commit_ns']!=v['commit_ns'])
    start=pair[0]['use_ns']//1000000
    require(pair[0]['rx_ns']>=45000*10**6 and pair[1]['ready_ns']-pair[0]['ready_ns']==260*10**6,'fault injection')
    summary=[]
    for s,r in a.items():
        v=b[s]
        require(r['shape_sha256']==v['shape_sha256'] and r['route_sha']==v['route_sha'],'room geometry')
        equal=min(int(r['end_ms']),int(v['end_ms']),start-20)//20
        with tape('ahead',r) as good,tape('stall',v) as bad:
            require(np.array_equal(good['warm'],bad['warm']),'initialization')
            first={}
            for k in ['plant','command','requested','mit']:
                x,y=good[k],bad[k]
                prefix(x,y,equal)
                n=min(len(x),len(y))
                diff=np.flatnonzero((x[:n]!=y[:n]).reshape(n,-1).any(axis=1))
                first['first_'+k]=int(diff[0]*20+20) if diff.size else None
        reached=int(int(v['end_ms'])>=start and (not v['fault_ms'] or int(v['fault_ms'])>=start))
        expired=int(reached and v['reason']=='image_deadline' and v['fault_ms']==v['expected_ms'])
        require(not expired or v['revoked']=='1' and v['complete']==v['qualified']=='0','uncontrolled stop')
        summary.append(dict(site=s,source_pair=pair[0]['seq'],start_ms=start,same_ms=equal*20,**first,
            reached=reached,expired=expired,reason=v['reason'],normal=r['reason'],stopped=v['quiet_ms'],
            zero=v['zero_ms'],travel=v['travel_mm'],yaw=v['yaw_deg'],fault=v['fault_ms'],revoked=v['revoked'],
            active=int(any(abs(float(v[k]))>1e-6 for k in ['pre_vx','pre_vy','pre_wz']))))
    save(dest,summary)
    print({k:sum(r[k] for r in summary) for k in ('reached','expired','active')})
if __name__=='__main__':
    from pathlib import Path
    import sys
    compare(*map(Path,sys.argv[1:]))
