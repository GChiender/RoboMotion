"""Cross-process check. Parent keeps only proof + stream and passes a closed copy to each child."""
from contextlib import closing, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip
import io
import json
import os
import subprocess
import sys

from . import resume, resume_run as live
from .resume_run import require, renew, link, OFFSETS, q
from .resume_check import check


def child(job,counts,folder,generation,proof,frames):
    root=Path(folder)
    source=root/f'cold-{generation}.db'
    dest=root/f'cold-{generation+1}.db'
    proof=renew.Proof(**proof)
    with closing(renew.restore(job,counts,source,proof,frames[1][0])) as agent:
        checks=live.probe(agent,proof,frames[0],frames[1][0])
        outputs=[]
        for t,stopped,obs in frames[1:]:
            out=agent.tick(t,stopped,**obs)
            require(out['status']=='REVIEW' and not out['permit'] and not out['complete'] and
                    out['effects']==['STOP','ALERT'] and out['action_id']==proof.pending and
                    out['index']==proof.cursor,'review')
            outputs.append(out)
        following=resume.advance(agent,source,dest)
        require(q.sha(source)==proof.digest and following.last_ms==frames[-1][0],'cold handoff')
    return dict(pid=os.getpid(),proof=asdict(following),checks=checks,outputs=outputs)


def trial(work,ref,root):
    scene,legs,r,row,_=work
    job=r['site']+'-'+r['case']
    duration=int(row['duration_ms'])
    warm=live.Session(root,duration)
    with patch.object(link,'RECONNECT',duration),patch.object(link.mission,'Dispatch',warm),redirect_stdout(io.StringIO()):
        got=link.run((root,scene,legs,r['case']))
    require(not got['error'] and got['raw_sha256']==ref['trace'],'warm trace')
    record=json.loads(gzip.decompress((root/job/(job+'.json.gz')).read_bytes()))
    trigger=record['result']['trigger_ms']
    events=record['events'][trigger//200:]
    anchor,proof=warm.images[0]
    (root/'cold-0.db').write_bytes(anchor.read_bytes())
    pids=set()
    segment=[]
    for i,offset in enumerate(OFFSETS):
        start=offset//200
        end=OFFSETS[i+1]//200 if i+1<len(OFFSETS) else len(events)
        section=events[start-1:end]
        data=dict(job=job,counts=warm.counts,folder=str(root),generation=i,proof=asdict(proof),
                  frames=[[e['ms'],e['stopped'],e['observations']] for e in section])
        # A new Python interpreter each time. Child receives observations only, no desired actions.
        proc=subprocess.run([sys.executable,'-B','-m','s2r_stride.resume_isolated','worker'],
                 text=True,input=json.dumps(data),capture_output=True,timeout=25,check=True)
        res=json.loads(proc.stdout)
        require(res['pid']!=os.getpid() and res['pid'] not in pids,'worker not isolated')
        pids.add(res['pid'])
        for generated,event in zip(res['outputs'],section[1:],strict=True):
            require(generated=={k:event[k] for k in generated},'different result')
        next_proof=renew.Proof(**res['proof'])
        target=warm.images[i+1][0] if i+1<len(OFFSETS) else warm.final/(job+'.db')
        require(q.sha(root/f'cold-{i}.db')==proof.digest and
                q.sha(root/f'cold-{i+1}.db')==q.sha(target)==next_proof.digest,'SQLite mismatch')
        segment.append(dict(offset_ms=offset,frames=len(res['outputs']),end_ms=next_proof.last_ms,
                         same_sqlite=True,**res['checks']))
        proof=next_proof
    require(sum(s['frames'] for s in segment)==35,'tail')
    return dict(site=r['site'],phase=r['case'],duration_ms=duration,trace=ref['trace'],workers=len(pids),
                status='REVIEW',pending=proof.pending,segments=segment)


def check_isolation():
    cases,_=check(live.HERE/'正式')
    _,work=live.jobs()
    results=[]
    for job,ref in zip(work,cases,strict=True):
        if ref['site']=='U801':
            with TemporaryDirectory() as tmp:
                results.append(trial(job,ref,Path(tmp)))
    require(len(results)==6,'selected cases')
    return dict(offline=True,device=False,authorized=False,source=q.sha(Path(__file__)),cases=results,
                workers=sum(r['workers'] for r in results),
                frames=sum(s['frames'] for r in results for s in r['segments']))


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        print(json.dumps(child(**json.load(sys.stdin))))
    else:
        print(json.dumps(check_isolation(),indent=2))
