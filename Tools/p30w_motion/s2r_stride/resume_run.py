"""Run new SE2 trajectories, cycling live review engines six times per interrupted route."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip
import json
import sqlite3
import sys

import numpy as np

from s2r_response import renew
from s2r_response.renew import require
from s2r_response import renew_run as prev
from s2r_response.renew_run import link, q, outage, audit, table
from . import resume

HERE=q.ROOT/'unit_tests/task_p30w_s2r_stride/resume'
REFERENCE=prev.HERE/'正式/恢复.csv'
PIN='504c153df0e9d87f1f5f9f17e9e121a99a507069952a0126ad502ee0b611a49f'
OFFSETS=(200,400,1000,4000,6000,6200)


def rejected(fn,reason):
    try:
        fn()
    except ValueError as exc:
        require(str(exc)==reason,'unexpected guard '+str(exc))
        return 1
    raise ValueError('unsafe recovery '+reason)


def probe(agent,proof,old,now):
    """Replay the same payload twice, a conflicting one and an unrequested arrival."""
    graph=agent._dispatch._graph
    before=graph.db.total_changes
    ms,stopped,kwargs=old
    first=agent.tick(ms,stopped,**kwargs)
    conflict=rejected(lambda: agent.tick(ms,stopped,**dict(kwargs,connected=not kwargs['connected'])),
                      'conflicting duplicate')
    feedback=rejected(lambda: agent.tick(now,True,done=True,error_m=0.,error_deg=0.),'observation only')
    second=agent.tick(ms,stopped,**kwargs)
    require(first==second and first['status']=='DUPLICATE' and first['action_id']==proof.pending and
            first['index']==proof.cursor and not first['effects'] and not first['complete'] and
            not first['permit'] and graph.last_ms==ms==proof.last_ms and graph.db.total_changes==before,
            'repeat side effect')
    return dict(duplicates=2,conflicts=conflict,feedback_blocked=feedback,duplicate_cursor=second['index'],
                duplicate_id=second['action_id'],probe_writes=graph.db.total_changes-before)


class Session:
    """A single-writer harness. Trust lives outside the disposable review engines."""
    def __init__(self,root,delay):
        self.root=root
        self.final=root/'final'
        self.final.mkdir()
        self.delay=delay
        self.trigger=None
        self.image=None
        self.handoff=False
        self.generations=[]
        self.images=[]

    def __call__(self,job,db,counts):
        if db==':memory:':
            self.job,self.counts=job,counts
            self.agent=renew.Dispatch(job,db,counts)
        else:
            require(job==self.job and counts==self.counts and Path(db)==self.image and self.handoff,'handoff')
            self.reopen(self.proof.last_ms+200)
        return self

    @property
    def _graph(self):
        return self.agent._graph if self.image is None else self.agent._dispatch._graph

    def snapshot(self,path):
        if self.image is None:
            self.proof=renew.save(self.agent,path)
        else:
            self.proof=resume.advance(self.agent,self.image,path)
        self.image=path
        self.images.append((path,self.proof))
        self.handoff=True

    def close(self):
        try:
            if not self.handoff:
                self.agent.snapshot(self.final/(self.job+'.db'))
        finally:
            self.agent.close()

    def reopen(self,ms):
        old=self.last
        proof=self.proof
        elapsed=ms-self.trigger
        require(proof.last_ms==old[0]==ms-200 and elapsed==OFFSETS[len(self.generations)],'restart clock')
        self.agent=renew.restore(self.job,self.counts,self.image,proof,ms)
        self.handoff=False
        checks=probe(self.agent,proof,old,ms)
        ledger=prev.ledger_digest(self.image,proof,self.delay)
        parent=self.generations[-1]['ledger'] if self.generations else ''
        self.generations.append(dict(generation=len(self.generations)+1,offset_ms=elapsed,
                 restart_ms=ms,prior_connected=int(old[2]['connected']),cursor=proof.cursor,
                 pending=proof.pending,**checks,parent=parent,ledger=ledger))

    def tick(self,t,stopped,**kwargs):
        # The original protocol also injects a duplicate on the 4 s harness handoff.
        if self.trigger is not None and t==self.last[0]:
            require(t==self.trigger+3800,'duplicate timing')
            return self.agent.tick(t,stopped,**kwargs)
        if not kwargs['connected'] and self.trigger is None:
            self.trigger=t
        if self.trigger is not None:
            elapsed=t-self.trigger
            if elapsed in OFFSETS and elapsed!=link.RESTART:
                self.snapshot(self.root/f'checkpoint-{elapsed}.db')
                self.close()
                self.reopen(t)
        result=self.agent.tick(t,stopped,**kwargs)
        if self.trigger is not None and elapsed in OFFSETS:
            require(not kwargs.get('done') and result['status']=='REVIEW' and
                    not result['permit'] and not result['complete'] and
                    result['action_id']==self.proof.pending and result['index']==self.proof.cursor and
                    result['effects']==['STOP','ALERT'],'restored command')
            self.generations[-1].update(connected=int(kwargs['connected']),stopped=int(stopped),
                                       status=result['status'],permit=int(result['permit']))
        self.last=(t,stopped,kwargs)
        return result


def one(job):
    scene,legs,r,row,ref=job
    sid,case=r['site'],r['case']
    tag=sid+'-'+case
    delay=int(row['duration_ms'])
    old=prev.check_frozen(r,row)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        session=Session(root,delay)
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
        state=audit.database(session.final,data,steps)
        require(q.digest(raw)==got['raw_sha256']==ref['trace'],'different trace')
        require(data['checkpoint']==old['checkpoint'] and state==old['state'],'ledger state')
        info=dict(site=sid,phase=case,duration_ms=delay)
        j,idx=audit.phase(data)
        t=result['trigger_ms']
        require(idx==len(data['receipts'])==int(r['receipts']) and t==int(row['trigger_ms']),'receipts')
        post=data['events'][j+1:]
        pending=tag+':P30W:1:0:'+str(idx)
        dup=data['duplicate']
        require(dup['status']=='DUPLICATE' and not dup['permit'] and not dup['effects'] and
                all(x['index']==idx and x['action']==steps[idx] and x['action_id']==pending for x in [dup,*post]),
                'recovered identity')
        outage.verify_tail(data['events'][j:],t,idx,delay)
        a=np.array(data['trace'],dtype=float)
        stop=(audit.coast(scene,a,10*j,result['seed'])-10*j+1)*20
        require(stop==int(row['stop_ms']),'stop')
        generations=session.generations
        require(tuple(g['offset_ms'] for g in generations)==OFFSETS and
                generations[3]['ledger']==ref['checkpoint_sha'] and
                all(g['cursor']==idx and g['pending']==pending and
                    g['stopped']==int(g['offset_ms']>=stop) for g in generations),'checkpoint')
        require(all(q.sha(path)==proof.digest for path,proof in session.images),'image changed')
        fields=dict(**info,family=r['family'],trigger_ms=t,stop_ms=stop,cursor=idx,pending=pending,
                     restarts=len(generations),review_frames=len(post),id_matches=sum(e['action_id']==pending for e in post),
                     permits=sum(e['permit'] for e in post),new_receipts=sum(e['done'] for e in post),
                     executions=sum('EXECUTE' in e['effects'] or 'RESUME' in e['effects'] for e in post),
                     status=result['status'],device=0,events=len(data['events']),trace=got['raw_sha256'])
        return fields,[dict(**info,**g) for g in generations]


def jobs():
    cfg,all_jobs=prev.design()
    require(q.sha(REFERENCE)==PIN and link.RESTART==4000,'reference')
    batch=[job for job in all_jobs if job[3]]
    control=prev.rows(REFERENCE)
    require(len(batch)==len(control)==192,'roster')
    keys=['site','phase','duration_ms']
    for job,ref in zip(batch,control,strict=True):
        require(all(job[3][k]==ref[k] for k in keys),'reference order')
    return cfg,[(*job,ref) for job,ref in zip(batch,control,strict=True)]


def run(dest,n):
    require(1<=n<=5,'worker count')
    cfg,work=jobs()
    src=[Path(__file__),Path(resume.__file__),Path(renew.__file__),Path(prev.__file__),
         Path(audit.__file__),Path(outage.__file__),HERE/'plan.md',REFERENCE]
    hashes={str(f.relative_to(q.ROOT)):q.sha(f) for f in src}
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(one,work))
    require(link.design()==cfg and all(q.sha(q.ROOT/k)==v for k,v in hashes.items()),'sources changed')
    cases=[f for f,_ in results]
    cycles=[r for _,cc in results for r in cc]
    require(len(cases)==192 and len(cycles)==1152,'count')
    dest.mkdir()
    table(dest,'中断',cases)
    table(dest,'代次',cycles)
    report=dict(offline=True,device=False,authorized=False,model='SE2',sites=len(q.SITES),
                jobs=len(cases),restarts=len(cycles),offsets_ms=OFFSETS,inputs=cfg['inputs'],
                sources=hashes,origin={f.name:q.sha(f) for f in sorted(dest.iterdir())},
                python=sys.version.split()[0],sqlite=sqlite3.sqlite_version)
    with (dest/'核验.json').open('x') as fp:
        print(json.dumps(report,ensure_ascii=False,indent=2),file=fp)
    print('verified',len(cases),len(cycles))


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
