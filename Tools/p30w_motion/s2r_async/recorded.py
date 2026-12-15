"""Use the archived full D decisions and receipt epochs unmodified in a local veto path."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys,heapq,csv
import numpy as np
from s2r_dispatch import tape,extend
from s2r_dispatch.audit import physical,require,csv_out,sha
from s2r_dispatch.collate import load,write,read
from .schedule import MS,original,Calendar,simulate_ready,PROFILES,MANIFEST
from .lease import STEP,TTL


class Original:
    def __init__(self,rows,method,faults):
        self.c=Calendar()
        self.rows=rows
        self.base=rows[0]['seq']
        for r in rows:
            flags=tuple(int(v['alarm'] or v['near'] or v['uncertain']) for v in r['views'])
            require(any(flags)==bool(r['alarm'] or r['people_risk']),'pair mismatch')
            row=(r['seq'],r['stamp_ns'],r['ready_ns'],r['conversion_ns'],flags,r['strict_links'])
            self.c.add(row,[(at,person) for at,person,cam in r['early']])
            for err in r['invalid']:heapq.heappush(self.c.errors,(r['ready_ns'],err))
        for f in faults:heapq.heappush(self.c.errors,f)

    def tick(self,now):
        v=self.c.sample(now)
        x=self.rows[v['serial']-self.base] if v['serial'] is not None else None
        people=bool(any(self.c.gate.pending.values()) or x and x['people_risk'] or
                    any(self.rows[i-self.base]['people_risk'] for i in v['delivered']))
        return dict(admit=v['valid'],invalid=bool(v['fault']),person=people,block=v['alarm'],
          batch=v['serial'],full=v['delivered'],issues=[v['fault']] if v['fault'] else [],
          alerts=v['alerts'],telemetry=v['errors'],age_ns=v['age'],streak=v['streak'])


def phases(camera,out):
    source=original(camera)
    raw,faults=tape.stream(camera)
    require(source==raw,'input')
    records=[]
    history=[]
    for offset in range(20):
        gate=Original(source,'early',faults)
        start=source[0]['ready_ns']+offset*MS
        end=max(source[-1]['ready_ns'],faults[-1][0])
        f=a=g=n=permits=0
        first=None
        for now in range(start,end+STEP,STEP):
            v=gate.tick(now)
            if v['invalid'] and first is None:first=v['issues'][0]
            f+=len(v['full']);a+=len(v['alerts'])
            g+=len([s for s in v['telemetry'] if s.endswith(('_board','_rx','_terminal'))])
            permits+=v['admit']
            n+=1
            if offset==0:history.append((now,v['batch'],v['age_ns'],v['streak'],v['admit'],v['person'],
                      len(v['full']),len(v['alerts']),len(v['telemetry'])))
        require(f==5301 and a==sum(len(r['early']) for r in source) and g==len(faults),'lost data')
        records.append(dict(offset=offset,start_ns=start,ticks=n,delivered=f,alerts=a,faults=g,
                            initial=first,admit=permits))
    csv_out(out/'校时.csv',records)
    with (out/'逐拍.npz').open('xb') as z:
        np.savez_compressed(z,ticks=np.array(history,dtype='i8'),
          fields=['time_ns','seq','age_ns','streak','valid','person','pairs','tips','errors'])
    print('original',len(records),sum(r['ticks'] for r in records),sum(r['admit'] for r in records),flush=True)


def windows(rows,out):
    stamps=np.array([x['stamp_ns'] for x in rows],dtype='i8')
    errs=np.array([x['conversion_ns'] for x in rows],dtype='i8')
    results=[];counts=[];parts=[]
    for name,(cap,pc) in PROFILES.items():
        ready=[]
        for r in rows:
            v=r['ready_ns'] if cap is None else simulate_ready(r['stamp_ns']+cap*MS,
              ready[-1] if ready else 0,r['received_ns'],r['ready_ns'],pc)
            ready.append(v)
        ready=np.array(ready,dtype='i8')
        require(np.all(np.diff(ready)>0),'ordering')
        margin=stamps[:-1]+TTL-errs[:-1]-ready[1:]
        # Cover every control-phase alignment, including a whole tick to react.
        for i,slack in enumerate(margin):
            parts.append(dict(profile=name,seq=i,stamp_ns=stamps[i],margin_ns=errs[i],ready_ns=ready[i],
                    next_ns=ready[i+1],headroom_ns=slack,every_phase=int(slack>=STEP)))
        for offset in range(20):
            origin=rows[0]['ready_ns']+offset*MS
            spent=(origin-ready[1:])%STEP
            bad=spent>margin
            ix=np.flatnonzero(bad)
            longest=int(np.diff(np.r_[-1,ix,len(margin)]).max())
            counts.append(dict(profile=name,offset=offset,breaks=int(bad.sum()),longest_pairs=longest,
                  first_bad=int(ix[0]) if len(ix) else -1))
        group=counts[-20:]
        results.append(dict(profile=name,host_ms=cap or 0,service_percent=pc or 100,
           intervals=len(margin),eligible=int((margin>=0).sum()),every_phase=int((margin>=STEP).sum()),
           min_slack_ms=margin.min()/MS,median_ms=np.median(margin)/MS,
           p95_ms=np.percentile(ready-stamps+errs,95)/MS,worst_phase_breaks=max(x['breaks'] for x in group),
           best_phase_breaks=min(x['breaks'] for x in group),
           shortest_run_max=min(x['longest_pairs'] for x in group)))
    csv_out(out/'相邻.csv',parts)
    csv_out(out/'相位.csv',counts)
    csv_out(out/'预算.csv',results)
    print('models',[(r['profile'],r['every_phase'],r['worst_phase_breaks']) for r in results],flush=True)


def one(job):
    cam,idx,inputs,old=job
    with patch.object(tape,'Gate',Original),patch.object(tape.sim,'Conservative',extend.Later):
        r=tape.run((cam,idx,inputs))
    folder=inputs[0]/r['folder']
    log=load(folder/'case.json')
    name=log['name']
    with np.load(folder/name/'trace.npz') as z,np.load(old/r['folder']/name/'trace.npz') as previous:
        h=r['trigger']//20
        for k in ['plant','mit','command','requested']:
            np.testing.assert_array_equal(z[k][:h],previous[k][:h])
        q=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        still=physical(q)
        spin3=np.linalg.norm(q[:,10:13],axis=1)
        r.update(end_2s=int(still[-101:].all()),end_3axis=int(max(spin3[-126:])<=.05),
            after_motion=int(z['requested'][h:].any()),prior=sha(old/r['folder']/name/'trace.npz'),
            resumed=bool(load(folder/name/'review.json')['restarts']))
    return r


def main(camera,maps,prev,out):
    tape.offline()
    require(sha(maps)==tape.MAPS,'layout')
    data=load(maps)
    out.mkdir()
    write(out/'inputs.json',dict(camera=MANIFEST,maps=tape.MAPS,sequences=tape.SEQS,
          script=sha(Path(__file__)),previous=sha(prev/'复验.csv')))
    windows(original(camera),out)
    phases(camera,out)
    jobs=[(camera,k,(out,name,data[name],model,mode,'camera'+str(k)),prev)
          for name in ('P01','P46') for model in tape.DYNAMICS for mode in tape.MODES for k in tape.SEQS]
    with ProcessPoolExecutor(4) as pool:runs=list(pool.map(one,jobs))
    existing={x['folder']:x for x in read(prev/'复验.csv')}
    for r in runs:
        p=existing[r['folder']]
        require(r['prior']==p['trace'],'reference')
        for key in ('veto_ms','stable_ms','max_mm','review_ms'):
            r['old_'+key]=p[key]
    csv_out(out/'运动接入.csv',runs)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
