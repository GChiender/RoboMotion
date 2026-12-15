"""Repeat entire U missions with a fresh LangGraph engine at each review-only restart."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv
import gzip
import json
import sqlite3
import sys

import numpy as np

from s2r_pivot import outage, review
from s2r_lookahead import link, link_audit as audit
from s2r_sweep.clock_review import table
from . import renew
from .renew import require

q=link.q
OLD=q.ROOT/'unit_tests/task_p30w_s2r_pivot/main/重连'
HERE=q.ROOT/'unit_tests/task_p30w_s2r_response/renew'
PLAN='3d2f40f58503a2d3fe1daec1a8a1282281c870c8b54a887699e21a150b674758'
DELAYS=(200,6000)


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def design():
    cfg=link.design()
    require(q.sha(OLD/'设计.json')==PLAN and q.sha(OLD/'核验.csv')==review.PIN and
            q.sha(outage.OLD/'明细.csv')==outage.PIN,'controls')
    frozen=json.loads((OLD/'设计.json').read_text())
    require(frozen['inputs']==cfg['inputs'] and q.sha(Path(outage.__file__))==frozen['source']
            and cfg['restart_ms']==4000 and cfg['end_ms']==7000,'source or clock')
    history=rows(outage.OLD/'明细.csv')
    targets=rows(OLD/'核验.csv')
    require([(r['site'],r['phase'],int(r['duration_ms'])) for r in targets]==
            [(s,c,d) for s in q.SITES for c in link.CASES[1:] for d in DELAYS],'roster')
    original={(r['site'],r['case']):r for r in history}
    jobs=[]
    for s in q.SITES:
        for case in link.CASES:
            available=[r for r in targets if r['site']==s and r['phase']==case]
            for r in available or [None]:
                jobs.append((cfg['maps'][s],cfg['routes'][s],original[s,case],r))
    return cfg,jobs


class _Start:
    def __init__(self, start, session):
        self.start=start
        self._graph=start._graph
        self.session=session

    def tick(self,*a,**kw):
        return self.start.tick(*a,**kw)

    def snapshot(self,path):
        self.session.proof=renew.save(self.start,path)

    def close(self):
        self.start.close()


class _After:
    def __init__(self, restored, dest):
        self.restored=restored
        self.dest=dest

    def tick(self,*a,**kw):
        return self.restored.tick(*a,**kw)

    def close(self):
        try:
            self.restored.snapshot(self.dest)
        finally:
            self.restored.close()


class _Session:
    """Save the independent source proof and a separate final ledger for validation."""
    def __init__(self,case,final):
        self.case=case
        self.final=final
        self.proof=None

    def __call__(self,job,db,counts):
        self.counts=counts
        if db==':memory:':
            start=renew.Dispatch(job,db,counts)
            return start if self.case=='nominal' else _Start(start,self)
        r=renew.restore(job,counts,db,self.proof,self.proof.last_ms+200)
        return _After(r,self.final/(job+'.db'))


def invalid(src, session, info, last):
    """Each test uses the original, immutable pre-restart snapshot or a dedicated copy."""
    proof=session.proof
    now=proof.last_ms+200
    job=src.stem
    digest=q.sha(src)
    require(digest==proof.digest,'changed snapshot')
    probes=[]
    for key in ('age','digest','route','wrong_task','cursor','acceptance','feedback','conflict'):
        path=src
        p=proof
        t=now
        name=job
        counts=session.counts.copy()
        if key=='age':t=proof.last_ms+renew.MAX_GAP_MS+1
        if key=='digest':p=replace(p,digest='0'*64)
        if key=='route':
            counts[0]+=1
            counts[-1]-=1
            require(min(counts)>0,'route underflow')
        if key=='wrong_task':name=job+'-other'
        if key in ('cursor','acceptance'):
            path=src.with_name(key+'.db')
            path.write_bytes(src.read_bytes())
            with closing(sqlite3.connect(path)) as db,db:
                state=json.loads(db.execute('SELECT state FROM sessions').fetchone()[0])
                if key=='cursor':
                    state['cursor']+=1
                    db.execute('UPDATE sessions SET state=?',(json.dumps(state),))
                else:
                    result=db.execute('DELETE FROM events WHERE event=?',('t'+str(state['started_ms']),))
                    require(result.rowcount==1,'acceptance injection')
            p=replace(p,digest=q.sha(path))
        try:
            with closing(renew.restore(name,counts,path,p,t)) as a:
                if key=='feedback':
                    a.tick(now,True,done=True,error_m=0.,error_deg=0.)
                if key=='conflict':
                    obs=dict(last['observations'])
                    obs['connected']=not obs['connected']
                    a.tick(last['ms'],last['stopped'],**obs)
        except ValueError as exc:
            expected={'age':'stale','digest':'digest','route':'inconsistent checkpoint','wrong_task':'inconsistent checkpoint',
                      'cursor':'inconsistent checkpoint','acceptance':'inconsistent checkpoint',
                      'feedback':'observation only','conflict':'conflicting duplicate'}
            require(str(exc)==expected[key],str(exc))
            probes.append(dict(**info,probe=key,blocked=1,reason=str(exc)))
        else:
            raise ValueError('unexpected access '+key)
    require(q.sha(src)==digest,'snapshot modified')
    return probes


def check_frozen(r,row):
    site,case=r['site'],r['case']
    delay=int(row['duration_ms'])
    f=OLD/f'{site}-{case}-{delay}.json'
    require(q.sha(f)==row['digest'],'old patch')
    payload=json.loads(f.read_bytes())
    base=outage.reference(r)
    checked=outage.check(payload,r,delay,base)
    require(all(str(v)==row[k] for k,v in checked.items()),'old receipt')
    return payload


def ledger_digest(path,proof,delay):
    """Keep the byte digest for validation and log it. Compare only clock-independent contents."""
    require(q.sha(path)==proof.digest,'raw database')
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        sessions=db.execute('SELECT * FROM sessions ORDER BY mission').fetchall()
        events=db.execute('SELECT mission,event,digest,answer FROM events ORDER BY rowid').fetchall()
    name,event,token,body=events[0]
    row=json.loads(body)
    require(event=='t0' and len(row['model']['attempts'])==1,'provider')
    elapsed=[obj.pop('elapsed_ms') for obj in (row['model'],row['model']['attempts'][0])]
    require(all(t>=0 for t in elapsed),'provider timing')
    events[0]=(name,event,token,renew.engine.dump(row))
    logical=renew.engine.footprint([sessions,events])
    print('checkpoint',path.stem,delay,proof.digest,logical,*elapsed,flush=True)
    return logical


def one(job):
    scene,legs,r,row=job
    sid,case=r['site'],r['case']
    tag=sid+'-'+case
    nominal=case=='nominal'
    delay=0 if nominal else int(row['duration_ms'])
    if not nominal:
        old=check_frozen(r,row)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        final=root/'after'
        final.mkdir()
        session=_Session(case,final)
        with patch.object(link,'RECONNECT',delay),patch.object(link.mission,'Dispatch',session):
            got=link.run((root,scene,legs,case))
        require(not got['error'],got['error'])
        folder=root/tag
        raw=gzip.decompress((folder/(tag+'.json.gz')).read_bytes())
        data=json.loads(raw)
        result=data['result']
        with patch.object(q.ledger.route,'itinerary',lambda s: legs if s==scene else None):
            tasks,steps=q.ledger.intent(scene)
        require(data['tasks']==tasks and len(steps)==result['count'] and result['job']==tag,'intent')
        for obs in result['observations']:
            require(q.ledger.photo(folder/obs['file'])==obs['result']==obs['truth'],'panel')
        state=audit.database(folder if nominal else final,data,steps)
        require(q.digest(raw)==got['raw_sha256'],'run receipt')
        if nominal:
            require(got['raw_sha256']==r['raw_sha256'] and result['complete'] and result['passed']
                    and result['receipts']==len(steps) and result['checks']==3 and state['terminal']=='COMPLETED',
                    'changed nominal')
            return dict(site=sid,family=r['family'],panels=result['checks'],receipts=result['receipts'],
                        home_m=result['home_error_m'],events=len(data['events']),status=result['status'],
                        trace=got['raw_sha256'],device=0),[],None
        info=dict(site=sid,phase=case,duration_ms=delay)
        j,idx=audit.phase(data)
        t=result['trigger_ms']
        require(idx==len(data['receipts'])==int(r['receipts']) and t==int(row['trigger_ms']),'signed count')
        dup=data['duplicate']
        post=data['events'][j+20:]
        pending=tag+':P30W:1:0:'+str(idx)
        require(dup['status']=='DUPLICATE' and dup['reason']=='replay' and not dup['permit'] and
                not dup['effects'] and not dup['complete'] and len(post)==16,'duplicate')
        require(all(x['index']==idx and x['action']==steps[idx] and x['action_id']==pending
                    for x in [dup,*post]),'recovered identity')
        outage.verify_tail(data['events'][j:],t,idx,delay)
        require(data['checkpoint']==old['checkpoint'] and state==old['state'],'durable state')
        a=np.array(data['trace'],dtype=float)
        stop=(audit.coast(scene,a,10*j,result['seed'])-10*j+1)*20
        require(stop==int(row['stop_ms']),'stop')
        fields=dict(**info,family=r['family'],trigger_ms=t,stop_ms=stop,restart_ms=t+4000,
                    connected=int(post[0]['observations']['connected']),before_cursor=old['duplicate']['index'],
                    duplicate_cursor=dup['index'],cursor=idx,pending=pending,review_frames=len(post),
                    id_matches=sum(e['action_id']==pending for e in post),
                    initial_matches=sum(e['action_id']==pending for e in old['events'][20:]),
                    permits=sum(e['permit'] for e in post),new_receipts=sum(e['done'] for e in post),
                    executions=sum('EXECUTE' in e['effects'] or 'RESUME' in e['effects'] for e in post),
                    status=result['status'],device=0,events=len(data['events']),source_digest=row['digest'],
                    previous=row['trace'],trace=got['raw_sha256'],checkpoint_sha=ledger_digest(folder/(tag+'.db'),session.proof,delay))
        probes=invalid(folder/(tag+'.db'),session,info,data['events'][j+19])
        # Independently compare the serialized run, allowing only the fields listed in R4 to change.
        patch_data=dict(**info,duplicate=dup,action_ids=[e['action_id'] for e in post],
                        previous=row['trace'],digest=got['raw_sha256'])
        data['duplicate']=dict(dup,**{k:old['duplicate'][k] for k in ('index','action','action_id')})
        for original,actual in zip(old['events'][20:],post,strict=True):
            actual['action_id']=original['action_id']
        compact=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
        require(q.digest(compact)==row['trace'],'unexpected difference outside display metadata')
        return fields,probes,patch_data


def run(dest,n):
    require(1<=n<=8,'worker count')
    cfg,jobs=design()
    require(len(jobs)==224,'workload')
    for _,legs,_,_ in jobs:
        require(len(legs[-1])>1,'short final leg')
    sources=[Path(__file__),Path(renew.__file__),Path(audit.__file__),Path(outage.__file__),
             HERE/'plan.md',OLD/'核验.csv',OLD/'设计.json',outage.OLD/'明细.csv']
    hashes={str(f.relative_to(q.ROOT)):q.sha(f) for f in sources}
    with ProcessPoolExecutor(n) as pool:
        batch=list(pool.map(one,jobs))
    require(cfg==link.design() and all(q.sha(q.ROOT/k)==v for k,v in hashes.items()),'source drift')
    faults=[row for row,_,extra in batch if extra]
    nominal=[row for row,_,extra in batch if extra is None]
    probes=[p for _,items,_ in batch for p in items]
    require((len(faults),len(nominal),len(probes))==(192,32,1536),'counts')
    require(all(x['id_matches']==16 and not x['initial_matches'] and x['status']=='REVIEW' and
                not (x['permits'] or x['new_receipts'] or x['executions']) and x['cursor']==x['duplicate_cursor']
                for x in faults),'unaudited exit')
    dest.mkdir()
    for name,items in [('常规',nominal),('恢复',faults),('异常',probes)]:
        table(dest,name,items)
    with (dest/'重启事件.jsonl').open('x') as fp:
        for _,_,extra in batch:
            if extra:
                print(json.dumps(extra,separators=(',',':'),allow_nan=False),file=fp)
    record=dict(device=False,authorized=False,offline=True,model='SE2',maps=len(nominal),
                repeated=len(faults),invalid=len(probes),review_frames=sum(r['review_frames'] for r in faults),
                sources=hashes,origin={f.name:q.sha(f) for f in sorted(dest.iterdir())},
                sqlite=sqlite3.sqlite_version,python=sys.version.split()[0])
    with (dest/'验证.json').open('x') as fp:
        print(json.dumps(record,ensure_ascii=False,indent=2),file=fp)
    print('verified',len(faults),len(nominal),len(probes),record['review_frames'])


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
