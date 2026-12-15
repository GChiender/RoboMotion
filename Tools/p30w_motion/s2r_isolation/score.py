"""Recover the camera's original 20-ms phase, without compressing late decisions."""
from pathlib import Path
import numpy as np
import sys,json,os
from .factor import PREVIOUS,HERE,PIN,sha,design,intervals,read,save,select,require
from s2r_interleave.clock import observations,MS,CALL,TTL,WARM
from s2r_interleave.pins import SUSTAINED
from s2r_interleave.long_check import episodes
FIELDS=['terminal0','terminal2','detail0','detail2']
def ordered(r):
    due,submit,begin,decoded,primary,lane,a,b,native,feat,post,finish=(int(r[k+'_ns']) for k in
        'due submit begin decoded primary lane initial0 initial2 native feature post finish'.split())
    return (due<=submit<=begin<decoded<=primary<=lane<=a<=b<=feat<=post<=finish and decoded<=native<=feat and
       int(r['service_ns'])==finish-begin and int(r['wait_ns'])==begin-submit and int(r['due_latency_ns'])==finish-due and int(r['latency_ns'])==finish-submit)
def timeline(frames,delays,start=0):
    require(len(delays)+start==len(frames) and start>=0 and all(v>0 for v in delays),'coverage')
    previous=WARM if not start else frames[start-1][1]-frames[start-1][4]
    commit=-CALL
    out=[]
    for i,d in enumerate(delays,start):
        seq,f,r,dq,adjust,rx=frames[i][:6]
        require(seq==i+7 and f<r<dq<rx and adjust>=0,'timing input')
        ready=rx+d
        commit=max(ready,commit+CALL)
        use=(commit+CALL-1)//CALL*CALL
        deadline=(previous+TTL)//CALL*CALL
        out.append(dict(seq=seq,front_ns=f,rear_ns=r,dq_ns=dq,margin_ns=adjust,rx_ns=rx,latency_ns=d,ready_ns=ready,
                    commit_ns=commit,previous_ns=previous,use_ns=use,deadline_ns=deadline,slack_ns=deadline-commit,late=int(use-previous>TTL)))
        previous=f-adjust
    return out
def verify(rows,arm,load,ids,dues):
    last=None
    prior={}
    for i,(r,j,due) in enumerate(zip(rows,ids,dues,strict=True)):
        slot=int(r['slot'])
        require(slot in range(1 if arm=='serial' else 2) and r['arm']==arm and int(r['load'])==load and
                int(r['index'])==i-8 and int(r['warm'])==int(i<8) and int(r['seq'])==j and int(r['order'])==i
                and int(r['due_ns'])==due and ordered(r),'invalid telemetry')
        require(int(r['begin_ns'])>=prior.get(slot,-10**10),'alias')
        if last:
            require(r['origin']==last['origin'] and all(int(r[u+'_ns'])>=int(last[v+'_ns']) for u,v in [
                 ('submit','submit'),('post','finish'),('lane','initial2')]),'history order')
        prior[slot]=int(r['finish_ns']);last=r

def pct(a,p):
    return round(float(np.percentile(a,p)),2)
def batch(source,arm,load,rows,frames,ids,due,truth,full=False):
    verify(rows,arm,load,ids,due)
    hot=rows[8:]
    if full:
        ticks=timeline(frames,[int(r['due_latency_ns']) for r in hot])
    else:
        # Include warm arrivals under the actual cadence, then exclude them from statistics.
        ticks=timeline(frames[:1536],[int(r['due_latency_ns']) for r in rows],1144)[8:]
    for t,r,tr in zip(ticks,hot,truth[8:],strict=True):
        require(r['seq']==tr['seq'],'observation identity')
        t.update(source=source,arm=arm,load=load,measure_seq=int(r['seq']),slot=int(r['slot']),
             service_ns=int(r['service_ns']),wait_ns=int(r['wait_ns']),submit_lag_ns=int(r['submit_ns'])-int(r['due_ns']),
             crops=int(r['crops']),changes=sum(r[k]!=tr[k] for k in FIELDS),blocked_ns=int(r['lane_ns'])-int(r['primary_ns'])+int(r['post_ns'])-int(r['feature_ns']))
    late=[t for t in ticks if t['late']]
    amounts=[t['latency_ns'] for t in ticks]
    m=dict(name=source,arm=arm,load=load,pairs=len(ticks),late=len(late),maximum=max(amounts),p95=pct(amounts,95),
         median=pct(amounts,50),service95=pct([x['service_ns'] for x in ticks],95),wait95=pct([x['wait_ns'] for x in ticks],95),
         first_ms=late[0]['deadline_ns']//MS if late else None,slack=min(t['slack_ns'] for t in ticks),
         changes=sum(r[k]!=s[k] for r,s in zip(rows,truth,strict=True) for k in FIELDS),
         crops=sum(r['crops']!=s['crops'] for r,s in zip(rows,truth,strict=True)),
         slot1=sum(x['slot'] for x in ticks),runs=len(episodes(ticks)),
         start=int(rows[0]['origin'])+int(rows[0]['submit_ns']),end=int(rows[-1]['origin'])+int(rows[-1]['finish_ns']))
    require(not m['crops'],'changed crop count')
    return m,ticks

def factors(root):
    require(sha(PREVIOUS.parent/'SHA256SUMS')==PIN,'prior evidence')
    frames=observations(2,None)
    ids,due=intervals([t[5] for t in frames])
    stresses=json.loads((root/'负载.json').read_text())
    require([r['site'] for r in stresses]==['V'+str(k) for k in range(701,715)] and min(r['rounds'] for r in stresses)>0,'replay')
    group=[];ticks=[]
    reference=read(root/'实验1.csv')
    for i,(arm,load) in enumerate(design(),1):
        key='实验'+str(i)
        r,t=batch(key,arm,load,read(root/(key+'.csv')),frames,ids,due,reference)
        for n in stresses:
            require(n['start_ns']<r['start']<r['end']<n['end_ns'] if load else
                    r['end']<n['start_ns'] or r['start']>n['end_ns'],'invalid load window')
        require(not group or group[-1]['end']<r['start'],'experiment overlap')
        group.append(r);ticks.extend(t)
    pick=select(group)
    return dict(arm=pick,observations=group),ticks

def publish(root):
    doc,_=factors(root)
    with (root/'selection.tmp').open('x') as f:json.dump(doc,f,indent=2)
    os.link(root/'selection.tmp',root/'选择.json')
    print('selected',doc['arm'])
    for r in doc['observations']:
        print(r['name'],r['arm'],r['load'],r['late'],r['maximum']/MS,r['p95']/MS)

if __name__=='__main__':publish(Path(sys.argv[1]))
