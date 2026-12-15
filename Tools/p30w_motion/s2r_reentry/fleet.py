"""Offline standard patrol on 32 fixed maps. Never promote a map from a partial result."""
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from . import brake,brake_all
from .brake import ROOT,ex,sha,require,load
from s2r_crossing.grade import read

def triplet(rows):
    require(len(rows)==3 and len({r['site'] for r in rows})==1 and
        {r['kind'] for r in rows}==set(brake.KINDS) and
        all(r[f] in ('0','1') for r in rows for f in ['old_passed','passed']),'invalid group')
    return dict(site=rows[0]['site'],previous=sum(int(r['old_passed']) for r in rows),
        passed=sum(int(r['passed']) for r in rows),deployment='REVIEW',
        flags={r['kind'][6:]:r['reason'] for r in rows if r['passed']=='0'})

def entries():
    src=ROOT/'正式'
    p=src/'全量对照.csv'
    meta=load(src/'扩展回执.json')
    require(meta['device'] is False and sha(p)==meta['tables'][p.name],'source')
    rows=read(p)
    require(len(rows)==96 and {r['site'] for r in rows}=={'U'+str(i) for i in range(801,833)},'roster')
    return rows

def fleet():
    rows=entries()
    data=[triplet([r for r in rows if r['site']==s]) for s in sorted({r['site'] for r in rows})]
    return dict(maps=data,complete_triplets=sum(r['passed']==3 for r in data),
        previous_triplets=sum(r['previous']==3 for r in data),simulated=True,
        strategy='long',device=False,authorized=False,deployment='REVIEW')

def standard(site,side):
    key=['standard','medium',site,'avoid_'+side,'lookout']
    row,=[r for r in entries() if [r['site'],r['kind']]==key[2:4]]
    jobs=brake_all.prepare(ROOT/'三维',ROOT/'扩展/三维')
    _,d,record,old,split=[job for job in jobs if job[2]['result']['job']==key][0]
    with TemporaryDirectory(prefix='offline-standard-') as p:
        root=Path(p)/'三维'
        base=ex.old.folder(root,key)/key[3]/key[4]/'mask/alert'
        ex.study.runs.e.previous.sim.tx.prepare(base,d['cfg']['maps'])
        new=brake.run((root,ex.study.model(),d,key))
        require(new==record,'receipt')
        pair,(_,r)=brake_all.one((root,d,new,old,split))
        require({k:'' if v is None else str(v) for k,v in pair.items()}==row,'pair')
        return dict(site=site,case=side,strategy='long',screen=r['passed'],reason=r['reason'],
             provider=r['provider'],proposal='scripted',steps=r['steps'],ack=r['signed'],panels=r['panels'],
             trace=r['trace'],reproduced=True,device=False,authorized=False,deployment='REVIEW')

if __name__=='__main__':
    try:
        method={'fleet':fleet,'standard':standard}[sys.argv[1]]
        print(json.dumps(method(*sys.argv[2:]),ensure_ascii=False))
    except Exception as exn:
        print(json.dumps(dict(error=type(exn).__name__,device=False,authorized=False,deployment='REVIEW')))
        raise SystemExit(3) from exn
