"""Offline schedule audit at actual paired receive times. No release command exists here."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from s2r_async.recorded import Original
from s2r_recovery import budget_replay as old
from s2r_mission.branch import read,csv_out,require
from s2r_visibility.window import STEP,TTL,spans,longest
from .budget import allowance

MS=10**6
def replay(src,frames,terminal,vals,extra):
    out=[]
    prev=0
    for k,v in enumerate(vals):
        i=int(v['seq'])
        r=src[i]
        pair=frames[2*i:2*i+2]
        for cam in (0,2):
            require(v['first%d_match'%cam]==v['full%d_match'%cam]=='1','decision')
        require(i==4473+k and int(v['warm'])==0 and all(m['seq']==i for m in pair),'sequence')
        start=max(prev,r['received_ns'])
        done=start+int(v['service_ns'])+extra[i]
        alerts=[]
        for _,person,cam in r['early']:
            at=start+int(v['first'+cam[-1]+'_ns'])
            require(start<=at<=done,'emission')
            alerts.append([at,person,cam])
        age=done-r['stamp_ns']
        gap=done-prev if prev else 0
        errors=old.issues(age,r['conversion_ns'],gap,r['skew_ns']+sum(x['uncertainty_ns'] for x in pair))
        for f in pair:
            errors.extend(f['invalid'])
            require(max(y['host_ns'] for y in f['refs'].values())<=r['received_ns'],'link from future')
        if done>=terminal:errors.append('telemetry_ended')
        out.append(dict(r,ready_ns=done,early=alerts,age_ns=age,gap_ns=gap,invalid=sorted(set(errors))))
        prev=done
    return out
def table(subjects,root):
    src,frames,faults,terminal=old.load('D')
    extras=defaultdict(int)
    edge=defaultdict(set)
    for r in read(root/'实图/额外耗时.csv'):
        if r['session']=='D':extras[int(r['seq'])]+=int(r['ns'])
    for r in read(root/'实图/原图逐帧.csv'):
        if r['session']=='D' and r['edge']=='1':edge[int(r['seq'])].add(r['cam'])
    time=[];phases=[]
    for family in ['并行','优先']:
        inp=subjects if family=='并行' else subjects/'优先'
        raw=read(inp/'逐对.csv')
        for arm in sorted({r['arm'] for r in raw}):
            values=[v for v in raw if v['arm']==arm and v['warm']=='0']
            require(len(values)==576,'coverage')
            for mode in ('normal','shadow'):
                additions=extras if mode=='shadow' else defaultdict(int)
                series=replay(src,frames,terminal,values,additions)
                x=np.array([r['stamp_ns'] for r in series])
                u=np.array([int(r['service_ns'])+additions[int(r['seq'])] for r in values])
                err=np.array([r['conversion_ns'] for r in series])
                done=np.array([r['ready_ns'] for r in series])
                rx=np.array([r['received_ns'] for r in series])
                budget=allowance(x,u,err)
                gap=x[:-1]+TTL-err[:-1]-done[1:]
                keys=dict(family=family,arm=arm,mode=mode)
                time.append(dict(**keys,bridges=int((gap>=0).sum()),reliable=int((gap>=STEP).sum()),
                     budget_ms=budget/MS,worst_gap_ms=float(-gap.min())/MS,
                     sum_gap_ms=float((-gap).clip(min=0).sum())/MS,overdue=int((done+err-x>TTL).sum()),
                     queue_ms=float(max(done-rx-u))/MS))
                for j in range(20):
                    gates=Original(series,'early',[(t,n) for t,n in faults if x[0]<=t<=done[-1]])
                    if mode=='shadow':
                        for idx,(at,msg) in enumerate(gates.c.queue):
                            s=msg[0]
                            flags=tuple(2 if not v and c in edge[s] else v for c,v in zip(('video0','video2'),msg[4],strict=True))
                            gates.c.queue[idx]=(at,(*msg[:4],flags,msg[5]))
                    origin=src[4473]['ready_ns']+j*MS
                    start=old.tick(int(done[0]),origin)
                    permit=delivered=0
                    first=None
                    for t in range(start,int(done[-1])+STEP,STEP):
                        tick=gates.tick(t)
                        permit+=int(tick['admit'])
                        delivered+=len(tick['full'])
                        if first is None and tick['invalid']:first=tick['issues'][0]
                    require(delivered==len(values),'incomplete')
                    chain=longest(spans(done,x+TTL-err,origin))
                    phases.append(dict(**keys,phase_ms=j,max_chain=chain,deliveries=delivered,permits=permit,first=first))
    return time,phases

def main(subjects,root,dest):
    times,phases=table(subjects,root)
    dest.mkdir()
    csv_out(dest/'时限.csv',times)
    csv_out(dest/'回放.csv',phases)
    print('timing',len(times),'gates',len(phases),'permits',sum(p['permits'] for p in phases),'max_chain',max(p['max_chain'] for p in phases))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
