"""Check bounded experiments independently against controller inputs and physical history."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_drift import audit
from . import score,ablation,relative,mount
from .score import np,require,sha,load,csv_out,sys,g


def input_check(folder):
    path=folder/load(folder/'result.json')['name']
    with np.load(folder/'hold.npz') as h,np.load(folder/'monitor.npz') as m,np.load(path/'trace.npz') as z:
        t=h['clock'][160:]
        cap=m['anchors'][80:,1].astype(bool)
        mit=z['mit'][:,-4:]
        v=t[:,5:9]
        truth=z['plant'][:,25:29]
        delta=np.zeros_like(v)
        residual=[]
        n=0
        for i in range(len(t)):
            if not cap[i]:
                n=0
                continue
            if n<5:
                n=n+1 if np.max(abs(v[i]))<=.15 else 0
                if n==5:
                    j=i
                    drift=np.zeros(4)
                continue
            s=v[i-1:i+1]
            drift=(drift+np.where(abs(s)>.002,s,0).sum(0)*.01).clip(-.15,.15)
            residual.extend(abs((truth[i-1]-truth[j-1])-drift))
            delta[i]=-.8*min(i-j,10)*drift
        require(np.allclose(delta,mit[:,:,2],atol=1.e-12,rtol=0) and not mit[cap,:,3].any() and
                not mit[cap,:,:2].any() and not (abs(delta)>1.200001).any(),'relative effort')
        active=np.flatnonzero(abs(delta).max(axis=1)>1.e-10)
        return dict(active_ticks=len(active),first_ms=int(active[0])*20 if len(active) else None,
                max_effort=float(abs(delta).max()),saturated_ticks=int((abs(delta).max(axis=1)>=1.199999).sum()),
                rmse_end_proxy=np.sqrt(np.mean(np.square(residual))) if residual else None,
                max_end_proxy=max(residual,default=None))


def compare(args):
    root,cam,maps,prev,period,entry=args
    base=root/'45'
    rec=entry['entry']
    r=rec['row']
    trial=rec['trial']
    folder=base/trial/r['folder']
    if trial=='normal':
        info,steps,resets,panels=score.single((root,maps,cam,45,rec,period))
        before=prev/'45'/'normal'/r['folder']
        def trace(f):
            return f/load(f/'result.json')['name']/'trace.npz'
        with np.load(trace(before)) as z,np.load(trace(folder)) as y:
            n=min(len(z['plant']),len(y['plant']))
            changes=np.flatnonzero(np.any(y['mit'][:n]!=z['mit'][:n],axis=(1,2)))
            split=int(changes[0]) if len(changes) else n
            for key in ('warm','plant','requested','command','observations','torques','mit'):
                a,b=y[key],z[key]
                k=len(a) if key=='warm' else split
                require(np.array_equal(a[:k],b[:k]),key+' prefix')
            if len(changes):
                d=y['mit'][split]-z['mit'][split]
                require(not d[:-4].any() and not d[-4:,[0,1,3,4,5]].any() and
                        np.array_equal(y['command'][split],z['command'][split]),'paired state')
        info.update(before=load(before/'result.json')['end'],matched_ticks=split)
    else:
        with mount.mount(45):
            info,steps,resets=audit.check((base,maps,cam,'持续检查',rec))
        panels=[]
    info.update(input_check(folder))
    return info,steps,resets,panels


def main(root,source,cam,prev,out):
    g.d.offline()
    maps=load(source/'全部地图.json')
    design=load(root/'冻结.json')
    require(design['method']==sha(Path(relative.__file__)) and design['script']==sha(Path(ablation.__file__)),'archive')
    jobs=[]
    for key,e in zip(ablation.joblist(),load(root/'运行.json'),strict=True):
        require(key==(e['entry']['row']['site'],e['entry']['trial']),'trial')
        jobs.append((root,cam,maps,prev,design['noise_ticks'],e))
    with ProcessPoolExecutor(8) as pool:data=list(pool.map(compare,jobs))
    out.mkdir()
    csv_out(out/'任务.csv',[r[0] for r in data[:10]])
    csv_out(out/'滑移.csv',[r[0] for r in data[10:]])
    for idx,name in enumerate(['回执','恢复','点检'],1):
        csv_out(out/(name+'.csv'),[v for r in data[:10] for v in r[idx]])
    for r,*_ in data:
        print(r['site'],r['scenario'],r.get('before',''),r['reason'],r.get('strict',''),r['active_ticks'],r['max_effort'],r.get('lag_ms'))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
