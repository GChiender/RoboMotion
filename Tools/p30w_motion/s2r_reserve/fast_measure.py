"""Reconcile per-view checksums, original clocks and queue budgets without raw image access."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

from .fast_core import queue, canonical, TTL
from s2r_visibility.scene_windows import D, SOURCES, digest, require, read

MS=1_000_000
N=576
LO=4473
ARMS=('base','split','split2','base2')


def dist(v):
    y=np.array(v,dtype=float)/MS
    return dict(zip(('min','p05','p50','p95','p99','max'),
                    np.percentile(y,[0,5,50,95,99,100]).round(6).tolist(),strict=True))


def save(path, rows):
    with path.open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(path, priority=False):
    files=[D/x for x in ('gpu.jsonl','full.jsonl','frames.jsonl')]
    locks={p.name:digest(p) for p in files}
    require(all(locks[p.name]==SOURCES[p] for p in files),'source')
    gpu,full,frames=(read(p) for p in files)
    startup=json.loads((path/'启动.json').read_text())
    require(startup['code']==digest(Path(__file__).with_name('fast_pair.py')),'capture version')
    require(startup['tape']==locks['gpu.jsonl'],'original')
    require(len(startup['warm_ns'])==8 and min(startup['warm_ns'])>0,'warm')
    arms=ARMS
    if priority:
        arms=('base','splitPriority','splitPriority2','base2')
        version=json.loads((path/'版本.json').read_text())
        require(version['priority']==digest(Path(__file__).with_name('fast_priority.py')),'priority version')
    groups={a:[] for a in arms}
    with (path/'逐对.csv').open() as stream:
        for item in csv.DictReader(stream):
            arm=item['arm']
            r={k:(v if k.startswith(('terminal','detail','arm')) else int(v)) for k,v in item.items()}
            seq=r['seq']
            require(seq==LO-8+len(groups[arm]) and (seq<LO)==bool(r['warm']),'coverage')
            require(0<r['decode_ns']<=r['first0_ns']<=r['first2_ns']<=r['feature_ns']<=r['done_ns']==r['service_ns'],'stage')
            require(0<r['native_ns']<=r['feature_ns'] if arm.startswith('split') else not r['native_ns'],'branch')
            for j,v in enumerate(gpu[seq]['views']):
                s=str(j*2)
                equal=r['terminal'+s]==hashlib.sha256(canonical(v).encode()).hexdigest()
                fields=['first','full','fallback','ego_valid']
                require(equal==all(r[k+s+'_match'] for k in fields),'digest vs check')
                for k in ('first','full'):
                    require(not r[k+s+'_match'] or r[k+s+'_alarm']==v[k]['alarm'],'flag')
                require(not r['first'+s+'_alarm'] or r['full'+s+'_alarm'],'lost alarm')
                require(len(r['detail'+s])==64,'full detail')
            groups[arm].append(r)
    require(all(len(g)==N+8 for g in groups.values()),'missing run')
    return (startup,locks,groups,gpu[LO:LO+N],full[LO:LO+N],frames[2*LO:2*(LO+N)])


def clocks(gpu, full, frames):
    rows=[]
    for r,g,f,b in zip(full,gpu,frames[::2],frames[1::2],strict=True):
        require(g['seq']==f['seq']==b['seq']==r['seq']==LO+len(rows),'seq')
        require(g['done']==r['ready_ns'] and max(g['due'])==r['received_ns']==max(f['host_ns'],b['host_ns']),'delivery')
        require(r['stamp_ns']==min(f['stamp_ns'],b['stamp_ns']) and
                r['conversion_ns']==max(f['uncertainty_ns'],b['uncertainty_ns']),'source time')
        require(r['strict_links']==(f['strict'] and b['strict']) and not r['invalid'],'unusable')
        for a,v in zip((f,b),g['views'],strict=True):
            require(a['sha256']==v['sha256'] and a['camera']==v['camera'],'clock identity')
        dq=max(x['stamp_ns']+x['dequeue_ns'] for x in (f,b))
        rows.append(dict(seq=r['seq'],strict=int(r['strict_links']),stamp=r['stamp_ns'],uncertainty=r['conversion_ns'],
                         dequeue=dq,received=r['received_ns'],reference=r['ready_ns'],
                         infer_span=g['done']-g['infer'],alarm=int(r['alarm']),people=int(r['people_risk'])))
    return rows


def at(rows,key):
    return np.array([x[key] for x in rows],dtype=np.int64)


def stages(rows):
    service=at(rows,'service_ns')
    decode=at(rows,'decode_ns')
    first=at(rows,'first2_ns')
    feat=at(rows,'feature_ns')
    stats={k:dist(at(rows,k)) for k in ['read_ns','decode_ns','first0_ns','first2_ns','feature_ns','service_ns']}
    stats.update(to_first2=dist(first-decode),tail=dist(feat-first),post=dist(service-feat),
                 native_end=dist(at(rows,'native_ns')),no_decode=dist(service-decode),
                 below50=int(np.sum(service<=50*MS)),below30=int(np.sum(service<=30*MS)))
    hints=[min(p['first'+j+'_ns'] for j in ('0','2') if p['first'+j+'_alarm'])
           for p in rows if p['first0_alarm'] or p['first2_alarm']]
    stats.update(positive_n=len(hints),positive=dist(hints))
    bins=[]
    crops=at(rows,'crops')
    for count in sorted(set(map(int,crops))):
        group=service[crops==count]
        bins.append(dict(crops=count,n=len(group),**dist(group)))
    stats['by_crop']=bins
    return stats


def coverage(ts,delta,inbox,ready):
    ttl=ts+TTL-delta
    slack=ttl-ready
    adjacent=ttl[:-1]-ready[1:]
    require(np.all(np.diff(ready)>0),'order')
    budget=ttl[:-1]-inbox[1:]
    return dict(age=dist(ready-ts),single=int(sum(slack>=0)),budget=dist(budget),
                budget_negative=int(sum(budget<0)),bridged=int(sum(adjacent>=0)),
                spare20=int(sum(adjacent>=20*MS)),slack=dist(adjacent),
                gap_total_ms=round(float(np.maximum(-adjacent,0).sum()/MS),6))


def evaluate(source, out, priority=False):
    startup,locks,groups,gpu,full,frames=verify(source, priority)
    origin=clocks(gpu,full,frames)
    t,u,dequeue,rx,end=(at(origin,k) for k in ['stamp','uncertainty','dequeue','received','reference'])
    timeline={f'original_{k}':at(origin,k) for k in origin[0]}
    historic=dict(not_strict=[r['seq'] for r in origin if not r['strict']],infer=dist(at(origin,'infer_span')),receipt=dist(end-rx),
                  dequeued=dist(dequeue-t),arrived=dist(rx-t),period=dist(np.diff(t)),
                  transport=dist(rx-dequeue),alarm=int(at(origin,'alarm').sum()),
                  people=int(at(origin,'people').sum()),**coverage(t,u,rx,end))
    overview=dict(locks=locks,startup=startup,historic=historic,arms={},paired={})
    by_arm=overview['arms']
    summary=[]
    for a,all_rows in groups.items():
        rows=all_rows[8:]
        base=groups['base'][8:]
        evidence={k:sum(p[k+s+'_match'] for p in rows for s in ('0','2')) for k in ['first','full','fallback','ego_valid']}
        evidence['details']=sum(p['detail'+s]==b['detail'+s] for p,b in zip(rows,base,strict=True) for s in ('0','2'))
        evidence['alarms']=sum(p[stage+str(2*j)+'_alarm']==v[stage]['alarm']
                               for p,g in zip(rows,gpu,strict=True) for j,v in enumerate(g['views']) for stage in ('first','full'))
        evidence['warm_ego_misses']=sum(not p['ego_valid'+s+'_match'] for p in all_rows[:8] for s in ('0','2'))
        times=stages(rows)
        by_arm[a]=dict(warm=dist(at(all_rows[:8],'service_ns')),checks=evidence,times=times,profiles={})
        duration=at(rows,'service_ns')
        timeline[a+'_service']=duration
        for name,inbox in [('sim36',t+36*MS),('nominal100',t+100*MS),('dequeued',dequeue),('received',rx)]:
            results=queue(inbox,t,u,duration)
            done=np.array([z[0] for z in results],dtype=np.int64)
            wait=np.array([z[1] for z in results],dtype=np.int64)
            p=coverage(t,u,inbox,done)
            p.update(wait=dist(wait),queued=int(np.count_nonzero(wait)))
            by_arm[a]['profiles'][name]=p
            timeline[a+'_'+name+'_ready']=done
            timeline[a+'_'+name+'_prev_slack']=t[:-1]+TTL-u[:-1]-done[1:]
            summary.append(dict(arm=a,profile=name,n=N,updates=N-1,service50=times['service_ns']['p50'],
                                service95=times['service_ns']['p95'],single=p['single'],bridged=p['bridged'],
                                spare20=p['spare20'],age50=p['age']['p50'],wait99=p['wait']['p99'],
                                gap_total_ms=p['gap_total_ms']))
    for b,a in zip(('base','base2'),list(groups)[1:3],strict=True):
        diff=timeline[b+'_service']-timeline[a+'_service']
        overview['paired'][a]=dict(delta=dist(diff),faster=int(sum(diff>0)))
    print('profiles',summary)
    save(out/'预算.csv',summary)
    np.savez_compressed(out/'时序.npz',**timeline)
    (out/'汇总.json').write_text(json.dumps(overview,indent=2,ensure_ascii=False,allow_nan=False))
    return overview


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),'--priority' in sys.argv)
