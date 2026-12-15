"""Real delivery records as a veto at the entrance to the same simulated physical controller."""
import sys, json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_jointloop.condition import Gate,combine,source,MS
from s2r_contact.catalog import load,csv_out
from s2r_jointloop.mission import sha,write,require
from .mission import simulate,offline,sim,MODES,DYNAMICS,TEST,MAPS
from .audit import physical

SEQS=(0,2000,2775,4473,4700,5210)


def cut(rows,faults,seq):
    require(type(seq) is int and 0<=seq<len(rows) and rows[seq]['seq']==seq,'sequence')
    ready=rows[seq]['ready_ns']
    return rows[seq:],[(ts,kind) for ts,kind in faults if ts>=ready]


@lru_cache(maxsize=1)
def stream(folder):
    return source(folder,'D')


def run(job):
    camera,seq,inputs=job
    rows,faults=cut(*stream(camera),seq)
    start=rows[0]['ready_ns']
    g=Gate(rows,'early',faults)
    attached=[]

    class Tape(sim.Safety):
        def sample(self,t,visual,clear,beat):
            if hasattr(self,'at'):
                now=start+(t-self.at)*MS
                v=g.tick(now)
                require(all(rows[k-seq]['ready_ns']<=now for k in v['full']),'lookahead')
                attached.append(dict(t=t,now=now,record=v))
                combine(visual,v)
            return super().sample(t,visual,clear,beat)

    class Trigger(sim.Sensors):
        def update(self,t,w,monitor,goal,trigger):
            if trigger:
                require(not hasattr(monitor,'at'),'duplicate')
                monitor.at=t
            return super().update(t,w,monitor,goal,trigger)

    with patch.object(sim,'Sensors',Trigger),patch.object(sim,'Safety',Tape),patch.object(sim.sight,'marker',lambda *x:None):
        result=simulate(inputs)
    folder=inputs[0]/result['folder']
    write(folder/'delivered.json',attached)
    base=folder/result['name']
    log=load(base/'review.json')
    with np.load(base/'trace.npz') as f:
        plant=f['plant']
        q=np.vstack([f['warm'][-1],plant[:,:13]])
        cmd=f['command'];req=f['requested']
        stopped=physical(q)
    first=attached[0]['t']
    stop=next(a['t'] for a in attached if not a['record']['admit'])
    invalid=next(a for a in attached if a['record']['invalid'])
    review=next(e['ms'] for e in log['events'] if e['status']=='REVIEW')
    i=stop//20
    require(first==log['start'] and review==invalid['t'] and not req[i:].any() and
            all(not e['permit'] for e in log['events'] if e['ms']>=stop) and
            not log['replies'] and not log['hit'] and not log['issue'],'tape reaction')
    zero=int(np.flatnonzero(~cmd[i:].any(axis=1))[0])
    exact=np.flatnonzero(stopped[i:])
    return dict(seq=seq,site=result['site'],model=result['model'],mode=result['mode'],
         original_ns=start,delivered_age_ms=attached[0]['record']['age_ns']/MS,
         first_block=int(attached[0]['record']['block']),first_person=int(attached[0]['record']['person']),
         trigger=first,veto_ms=stop-first,review_ms=review-first,
         reason='|'.join(invalid['record']['issues']),speed=np.linalg.norm(q[first//20,7:9]),
         command_zero_ms=zero*20,stable_ms=int(exact[0])*20 if len(exact) else '',
         stable_final=int(stopped[-1]),max_mm=np.linalg.norm(q[first//20:,:2]-q[first//20,:2],axis=1).max()*1000,
         trace=result['npz'],folder=folder.name,delivered=sha(folder/'delivered.json'))


def main(camera,maps,out):
    offline()
    require(sha(maps)==MAPS,'layout')
    layout=load(maps)
    for line in (camera/'SHA256SUMS').read_text().splitlines():
        require(sha(camera/line[66:])==line[:64],'camera data')
    data=stream(camera)[0]
    require(len(data)==5301 and all(r['seq']==i for i,r in enumerate(data)),'frames')
    out.mkdir()
    jobs=[(camera,k,(out,name,layout[name],model,mode,'camera'+str(k))) for name in ['P01','P46']
          for model in DYNAMICS for mode in MODES for k in SEQS]
    write(out/'design.json',dict(camera=sha(camera/'SHA256SUMS'),code=sha(Path(__file__)),
          plan=sha(TEST/'rgb.md'),seqs=SEQS,maps=MAPS,shape=[2,2,2,6]))
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(run,jobs))
    csv_out(out/'接入.csv',rows)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
