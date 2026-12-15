"""Re-run the frozen U missions with early and late simulated reconnection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import base64,csv,gzip,json,sys
import numpy as np
from s2r_lookahead import link,link_audit as audit
from s2r_sweep.clock_review import table
from .context import HERE,write,load
from .free import require,sha
q=link.q
OLD=link.HERE/'正式'
PIN='15c65e2fbfa02465dbf21fa806c258c0b5ac9f350b949e9c0ebfc75f716a4f62'
DURATIONS=(200,6000)

def verify_tail(events,t,idx,delay):
    require(len(events)==36 and delay in DURATIONS,'end')
    for i,e in enumerate(events):
        require(e['ms']==t+200*i and e['observations']['connected']==(200*i>=delay) and
            e['index']==idx and not any(e[k] for k in ['permit','complete','done']) and
            (e['status'],e['reason'],e['effects'])==('REVIEW','lost_connected',['STOP','ALERT']),'unexpected grant or state')

def reference(r):
    job=r['site']+'-'+r['case']
    require(r['source']=='轨迹/'+job+'.jsonl' and r['verified']=='True','control')
    with (OLD/r['source']).open() as f:
        row=json.loads(next(f))
    raw=gzip.decompress(base64.b64decode(row["data"],validate=True))
    require(q.digest(raw)==row["sha256"]==r['raw_sha256'],'2s reference')
    return json.loads(raw)

def check(payload,r,delay,base):
    job=r['site']+'-'+r['case']
    data=dict(base)
    data['events']=list(base['events'])
    j,idx=audit.phase(base)
    t=int(r['trigger_ms'])
    require(j*200==t and payload['previous']==r['raw_sha256'],'origin')
    data['events'][j:]=payload['events']
    data['checkpoint']=payload['checkpoint']
    data['duplicate']=payload['duplicate']
    verify_tail(data['events'][j:],t,idx,delay)
    raw=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    require(q.digest(raw)==payload['digest'],'trace not reconstructable')
    dup=data['duplicate']
    require(dup['status']=='DUPLICATE' and not dup['effects'] and not dup['permit'] and not dup['complete'],'replay')
    post=data['events'][j+20:]
    key=job+':P30W:1'
    steps=payload['state']['route']
    for keyframe,offset in [('state',7000),('checkpoint',3800)]:
        audit.locked(payload[keyframe],key,idx,steps,t+offset)
    a=np.asarray(data['trace'],dtype=float)
    cut=j*10
    stop=int((audit.stable(a,cut)+1-cut)*20)
    require(stop==int(r['stop_ms']) and not a[cut:,6:8].any(),'passive stop')
    adapter=all(x['action_id']==payload['state']['active'] for x in post)
    return dict(site=r['site'],family=r['family'],phase=r['case'],duration_ms=delay,trigger_ms=t,stop_ms=stop,
        before_rest=int(delay<stop),offline_restart=int(delay>4000),restored_index=idx,duplicate_index=dup['index'],
        id_consistent=int(adapter),panels=int(r['panels']),receipts=int(r['receipts']),status=data['result']['status'],
        granted=sum(e['permit'] for e in data['events'][j:]),device=0,authorized=0,
        reference=r['raw_sha256'],trace=payload['digest'])

def task(args):
    dest,scene,legs,r,delay,simulate=args
    site=r['site']
    case=r['case']
    base=reference(r)
    job=site+'-'+case
    file=dest/(job+'-'+str(delay)+'.json')
    if simulate:
        with TemporaryDirectory() as tmp,patch.object(link,'RECONNECT',delay):
            result=link.run((Path(tmp),scene,legs,case))
            folder=Path(tmp)/job
            data=json.loads(gzip.decompress((folder/(job+'.json.gz')).read_bytes()))
            with patch.object(q.ledger.route,'itinerary',lambda s: legs if s==scene else None):
                tasks,steps=q.ledger.intent(scene)
            state=audit.database(folder,data,steps)
            require(data['tasks']==tasks and all(q.ledger.photo(folder/p['file'])==p['result']==p['truth']
                for p in data['result']['observations']),'itinerary and images')
            j,idx=audit.phase(data)
            payload=dict(previous=r['raw_sha256'],digest=result['raw_sha256'],events=data['events'][j:],
                duplicate=data['duplicate'],checkpoint=data['checkpoint'],state=state)
            check(payload,r,delay,base)
            write(file,payload)
    return dict(**check(load(file),r,delay,base),source='重连/'+file.name,digest=sha(file))

def main(dest,n,simulate=True):
    cfg=link.design()
    require(sha(OLD/'明细.csv')==PIN and cfg['reconnect_ms']==2000 and cfg['restart_ms']==4000,'control protocol')
    with (OLD/'明细.csv').open(encoding='utf-8-sig') as f:refs=[r for r in csv.DictReader(f) if r['case']!='nominal']
    require([(r['site'],r['case']) for r in refs]==[(s,c) for s in q.SITES for c in link.CASES[1:]],'roster')
    design=dict(controls=PIN,source=sha(Path(__file__)),plan=sha(HERE/'重连计划.md'),durations=list(DURATIONS),inputs=cfg['inputs'])
    if simulate:
        dest.mkdir()
        write(dest/'设计.json',design)
    require(load(dest/'设计.json')==design,'pins')
    jobs=[(dest,cfg['maps'][r['site']],cfg['routes'][r['site']],r,d,simulate) for r in refs for d in DURATIONS]
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(task,jobs))
    with TemporaryDirectory() as tmp:
        table(dest if simulate else Path(tmp),'核验',rows)
        if not simulate:require(sha(Path(tmp)/'核验.csv')==sha(dest/'核验.csv'),'audit drift')
    print('verified',len(rows),sum(r['id_consistent'] for r in rows))

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),len(sys.argv)==3)
