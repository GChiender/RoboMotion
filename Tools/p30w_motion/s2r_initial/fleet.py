"""Cross-check physical state prefixes, sensor vetoes, evidence and retained journals."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys,json
import numpy as np
from PIL import Image
from s2r_jointloop.audit import verify,receipt,gc
from s2r_rgb.maps import footprint
from s2r_contact.catalog import require,relative,read,load,sha,csv_out
from .matrix import validate
from .panel import Guard


def denied(events,ms,action):
    return bool(events and events[0]['ms']==ms and events[-1]['ms']>=ms+600
        and all(0<b['ms']-a['ms']<=200 for a,b in zip(events,events[1:]))
        and all(x['action_id']==action and x['status']=='REVIEW' and not (x['permit'] or x['done'] or x['complete'])
            and x['local_fault']=='panel_alarm' and set(x['effects'])=={'STOP','ALERT'} for x in events))


def end(labels):
    require(1<=len(labels)<=3 and all(v=='normal' for v in labels[:-1]),'inspection order')
    if labels[-1]=='alarm':return 'panel_alarm',len(labels)
    if labels[-1]=='unknown':return 'panel_unreadable',len(labels)
    require(labels[-1]=='normal' and len(labels)==3,'incomplete patrol')
    return 'complete',0


@lru_cache(maxsize=3)
def reference(folder):
    records=load(folder/'results.json')
    found={r['name']:r for r in records}
    require(len(found)==len(records),'repeated trial')
    return found


def check(folder,r):
    dest=folder/relative(r['name'])
    require(sha(dest/'trace.npz')==r['npz'] and sha(dest/'review.json')==r['decision'],'broken result')
    return dest,load(dest/'review.json')


def one(job):
    d,r,old,info=job
    name=r['name']
    home,v=check(d/'natural',r)
    base,prior=check(old,reference(old)[name])
    tape=home.with_suffix('.jsonl')
    require(sha(tape)==r['journal'],'ledger')
    journal=[json.loads(s) for s in tape.read_text().splitlines()]
    require(v['tasks']==prior['tasks'] and prior['reason']=='complete' and len(prior['checks'])==3,'plan')
    require(not v['unqualified'] and v['hit'] is None and not v['issue'],'physical fault')
    checks=v['checks']
    require(checks==prior['checks'][:len(checks)],'inspection changed')
    reason,station=end([c['predicted'] for c in checks])
    require(v['reason']==reason and r['why']==v['fault']==('panel_alarm' if station else None),'terminal')
    require(v['replies']==prior['replies'][:len(v['replies'])] and v['restarts']==prior['restarts'],'receipt changed')
    key=dict(layout=v['layout'],model=v['model'],trial=name)
    require((key['layout'],key['model'])==(info['layout'],info['model']),'map mismatch')
    station_rows=[]
    acknowledged=[]
    with np.load(home/'trace.npz') as new,np.load(base/'trace.npz') as ref:
        ob=verify(new)
        motion=new['plant']
        require(motion.shape==(len(ob),45) and np.isfinite(motion).all(),'physics')
        n=len(motion)
        cut=checks[-1]['ms']//20 if station else n
        for k in ('warm','axis','columns'):
            require(np.array_equal(new[k],ref[k]),'initial state')
        for k in ('plant','command','requested','mit','observations'):
            require(np.array_equal(new[k][:cut],ref[k][:cut]),'before alarm '+name+' '+k)
        full=int(np.array_equal(motion,ref['plant'][:n]))
        events={e['ms']:e for e in v['events']}
        require(len(events)==len(v['events']),'decision clock')
        for i,u in enumerate(v['replies']):
            j=u['ms']//20
            _,goal,yaw,inspect=v['tasks'][i]
            facts=receipt(motion[j-25:j],goal,yaw)
            require(u['accepted'] and u['index']==i and facts['pass_window'],'receipt')
            acknowledged.append(dict(**key,step=i,ms=u['ms'],action_id=u['id'],inspect=int(inspect),**facts))
        require(len({u['action_id'] for u in acknowledged})==len(acknowledged),'duplicate ack')
        for i,c in enumerate(checks,1):
            ms=c['ms']
            event=events[ms]
            k=event['requested']
            point,goal,yaw,inspect=v['tasks'][k]
            require(inspect and c['action_id']==event['action_id'] and i==c['station']==point+1,'station')
            path='station%d.png'%i
            with Image.open(home/path) as img:label=gc.classify(img)
            require(sha(base/path)==sha(home/path) and label==c['predicted']==c['expected'],'image')
            j=ms//20
            facts=receipt(motion[j-25:j],goal,yaw)
            require(facts['pass_window'],'point not reached')
            bound=[q for q in journal if q.get('action')==c['action_id']]
            require([q['kind'] for q in bound]==(['normal','consumed'] if label=='normal' else ['review'])
                 and bound[0]['ms']==ms and all(q['step']==k for q in bound),'evidence binding')
            if label=='normal':
                ack=acknowledged[k]
                require(ack['action_id']==c['action_id'] and ack['ms']==bound[-1]['ms'],'consumption')
            station_rows.append(dict(**key,station=i,step=k,ms=ms,action_id=c['action_id'],label=label,
                      image=path,sha256=sha(home/path),**facts))
        require(len(journal)==1+2*len(checks)-int(bool(station)),'extra evidence')
        tail=0
        drift=0.
        if station:
            last=checks[-1]
            tail=n-cut
            require(tail>=30 and len(acknowledged)==station_rows[-1]['step'],'alarm was accepted')
            require(denied([e for e in v['events'] if e['ms']>=last['ms']],last['ms'],last['action_id']),'review')
            require(not ob[cut:,17].any() and ob[cut:,18].all() and not new['requested'][cut:].any()
                    and not new['command'][cut:].any(),'motion grant')
            drift=np.max(np.linalg.norm(motion[cut:,:2]-motion[cut-1,:2],axis=1))*1000
            require(Guard.restore(tape).reason=='panel_alarm','latch lost')
        else:
            require(n==len(ref['plant']) and len(acknowledged)==len(v['tasks']) and v['events'][-1]['complete'],'return')
        result=dict(**key,family=info['family'],name=info['name'],geometry=info['geometry'],length_m=info['length_m'],
            detours=info['detours'],tasks=len(v['tasks']),ack=len(acknowledged),checks=len(checks),outcome=reason,
            alarm_station=station,returned=int(not station),duration_ms=20*n,reference_ms=int(round(float(info['duration_s'])*1000)),
            reference_ack=info['ack'],reference_peak_nm=info['peak_nm'],reference_over=info['over60_steps'],
            hold_ms=tail*20,hold_motion_mm=drift,prefix_ms=cut*20,whole_prefix_equal=full,
            restart=len(v['restarts']),trace_sha=r['npz'],reference_sha=reference(old)[name]['npz'])
    return result,station_rows,acknowledged


def run(d,main,new):
    meta=load(d/'design.json')
    rows=load(d/'results.json')
    lookup={r['id']:r for r in meta['rooms']}
    validate(list(lookup))
    groups={}
    for root,file in [(main,'48图双模型.csv'),(new,'新增双模型.csv')]:
        for info in read(root/file):
            folder=root/relative(info['path'])
            room=lookup[info['layout']]
            require(info['geometry']==footprint(room['size'],room['boxes']) and info['family']==room['family'],'map')
            groups[folder.parent.name]=(folder.parents[1],info)
    require(len(groups)==120==len(rows) and set(groups)=={r['name']for r in rows},'all layouts')
    with ProcessPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(one,[(d,r,*groups[r['name']])for r in rows]))
    for i,n in enumerate(['任务','点检','接受回执']):
        records=[entry[i] for entry in outputs] if not i else [r for entry in outputs for r in entry[i]]
        csv_out(d/(n+'.csv'),records)
        print(n,len(records))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
