"""Rescore every step in the saved camera/agent/body runs."""
import csv,json,sys
from pathlib import Path
import numpy as np
from .inputs import jsonl,MS,require,write,sha


def first_quiet(x,m):
    levels=(np.hypot(x[:,7],x[:,8])<=.01)&(np.abs(x[:,12])<=.05)
    bad=np.flatnonzero(~levels)
    first=max(m,25,int(bad[-1])+26 if bad.size else 0)
    return first if first<=len(x) else None


def check_after(events,m,requests):
    after=[e for e in events if e['ms']>=m*20]
    return bool(after and after[0]['ms']==20*m and np.all(requests[m:]==0) and
           all(not e['permit'] and 'STOP' in e['effects'] and e['decision'] in ('HOLD','REVIEW') for e in after))


def inspect(folder,source,r):
    key=r['id']+'_'+r['case']
    full=r['case'].startswith(('current','old'))
    doc=json.loads((folder/(key+'.json')).read_text())
    require(doc['result']==r,'result mismatch')
    a=dict(np.load(folder/(key+'.npz'),allow_pickle=False))
    q,u,t,events=a['plant'],a['command'],a['request'],doc['events']
    n=len(q)
    require(q.shape==(n,45) and t.shape==u.shape==(n,3) and a['mit'].shape==(n,16,6)
            and len(set(a['axis']))==16 and all(np.isfinite(a[k]).all() for k in a if k!='axis'),'bad arrays')
    require(len(events)==r['calls'] and all(e['ms']<j['ms'] for e,j in zip(events,events[1:])),'bad tick')
    m=r['trigger_ms']//20
    require(check_after(events,m,t) and not np.any(u[-25:]),'post-stop command')
    np.testing.assert_allclose(np.diff(np.vstack((np.zeros((1,3)),u)),axis=0),
                np.clip(t-np.vstack((np.zeros((1,3)),u[:-1])),[-.02,-.02,-.04],[.02,.02,.04]),atol=1e-12)
    rates=np.vstack([a['warm'],np.c_[np.hypot(q[:,7],q[:,8]),abs(q[:,12])]])
    current=source[r['first_batch']]
    selected=source[events[0]['batch']]
    ready=selected['ready_ns']
    require(r['trigger_ms']*MS>=current['ready_ns']-ready,'future data')
    for e in events:
        require(source[e['batch']]['ready_ns']<=ready+e['ms']*MS,'early decision')
        offset=80+e['ms']//20
        require(bool((rates[offset-25:offset]<=[.01,.05]).all())==e['stopped'],'false stop')
    require(r['confirmed_ms']==next(e['ms'] for e in events if e['ms']>=20*m and e['stopped']),'wrong confirmation')
    stats=dict(events=len(events),states=n,nonzero_after=int(np.any(u[m:]!=0,axis=1).sum()))
    if full:
        require(not np.any(t) and all(not e['permit'] for e in events),'unexpected motion')
        require(all(not e['range_confirmed'] for e in events) or r['case']=='current_range','invented proof')
        return stats
    stop=first_quiet(q,m)
    require(stop is not None and (stop-m)*20<=2200,'no sustained stop')
    stats['sustained_ms']=(stop-m)*20
    require(np.hypot(*q[m-1,7:9])>.10,'no running test')
    if r['case']=='camera_gap':
        require(r['trigger_reason']=='invalid' and current['views']['video2']['idx']==423,'drop')
        require(20*m*MS+ready-current['ready_ns']>250*MS,'drop before expiry')
    else:
        interval=20 if r['case']=='person_fast' else 200
        first=next(x for x in source[selected['batch']:] if x['near'] or x['uncertain'])
        require(first['views']['video2']['idx']==426 and current['views']['video2']['idx']==426,'wrong entry')
        require(0<=m*20*MS+ready-first['ready_ns']<interval*MS,'late observation')
        # Interpolate the pose at the estimated stamp only for displacement diagnostics.
        f=(first['views']['video2']['estimate_ns']-ready)/(20*MS)-1
        p=np.array([np.interp(f,np.arange(n),q[:,i]) for i in range(2)])
        stats['from_frame_m']=float(np.linalg.norm(q[int(f)+1:,:2]-p,axis=1).max())
        stats['frame_to_sustained_ms']=stop*20-(f+1)*20
        stats['frame_to_request_ms']=m*20-(f+1)*20
        require(abs(stats['frame_to_request_ms']-r['estimated_frame_to_request_ms'])<1e-6,'bad timestamp')
    stats['from_request_m']=float(np.linalg.norm(q[m:,:2]-q[m-1,:2],axis=1).max())
    require(abs(r['peak_displacement_m']-stats['from_request_m'])<1e-10,'wrong displacement')
    return stats


def run(root,dest):
    folder=root/'实录驱动停车'
    sources={k:jsonl(root/('时序_'+k)/'timeline.jsonl') for k in ('old','current')}
    plan=json.loads((folder/'plan.json').read_text())
    for rel,digest in plan['inputs'].items():
        path=Path(__file__).resolve().parents[1]/rel
        if not path.is_file():path=root/rel
        require(sha(path)==digest,'wrong source '+str(path))
    rows=json.loads((folder/'results.json').read_text())
    require(len(rows)==216 and len(plan['cases'])==6,'coverage')
    totals={}
    for k in plan['cases']:
        group=[r for r in rows if r['case']==k]
        require(len(group)==36 and set(r['id'] for r in group)=={f'P{i:02d}' for i in range(1,37)},'missing layout')
        for r in group:
            r.update(inspect(folder,sources['current' if k.startswith('current') else 'old'],r))
        totals[k]={field:[min(r[field] for r in group),max(r[field] for r in group)]
                   for field in ['trigger_ms','stop_delay_ms','nonzero_after','sustained_ms','from_request_m',
                            'from_frame_m','frame_to_request_ms','frame_to_sustained_ms','first_stale_ms']
                   if group[0].get(field) is not None}
    for i in range(1,37):
        one=[r for r in rows if r['id']==f'P{i:02d}' and r['case'].startswith('person_')]
        left,right=sorted(one,key=lambda a:a['case'])
        key=left['id']
        with np.load(folder/(key+'_person_fast.npz')) as x,np.load(folder/(key+'_person_poll.npz')) as y:
            t=left['trigger_ms']//20
            for name in ['plant','mit','command','request']:
                np.testing.assert_array_equal(x[name][:t],y[name][:t])
    card=dict(archive_sha=sha(folder/'results.json'),verification_sha=sha(Path(__file__)),
              total=len(rows),events=sum(r['events'] for r in rows),states=sum(r['states'] for r in rows),ranges=totals)
    dest.mkdir()
    write(dest/'audit.json',card)
    with (dest/'逐场核对.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
    print(card)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
