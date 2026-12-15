"""Retrospective comparison only. Frozen V10 output is joined AFTER decisions are frozen."""
from pathlib import Path
import sys
from itertools import groupby
import numpy as np
from s2r_coast.fresh_audit import REF,table
from s2r_rgb.inputs import jsonl,write,require,sha
from .clock_stream import prepare,uninterrupted,evaluate,synthetic,adapter,MS,STEP,TTL,ARC,PIN,fresh,rolling


def labels():
    path=fresh.VISION/'实录巡检01/本场检测/frames.jsonl'
    require(sha(path)==REF,'dense V10 output')
    dense=jsonl(path)
    clocks=fresh.clocks()
    cams=[]
    for j,cam in enumerate(fresh.f.CAMS):
        series=[]
        for pair,r in zip(clocks,dense[j::2],strict=True):
            link=pair[j]
            require(link['camera']==cam==r['camera'] and link['sha256']==r['sha256']
                    and link['sequence']==r['sequence'] and r['board_ns']==link['board_ns']
                    and r['alarm']==link['alarm'],'frame identity')
            series.append((link['raw_estimate_ns'],r['sequence'],int(r['alarm']),int(bool(r['near'] or r['uncertain']))))
        arr=np.asarray(series,dtype=np.int64)
        require(len(arr)==576 and np.all(np.diff(arr[:,0])>0) and np.all(np.diff(arr[:,1])==1),'source chronology')
        cams.append(arr)
    return cams


def targets(t,cams):
    # Temporal support stops at the last available mark, without extrapolation.
    known=(t>=max(a[0,0] for a in cams)) & (t+STEP<=min(a[-1,0] for a in cams))
    state=np.zeros(len(t),np.uint8)
    source=np.full((len(t),2),-1,dtype=np.int64)
    flags=np.zeros((len(t),2),dtype=np.uint8)
    for j,a in enumerate(cams):
        k=np.searchsorted(a[:,0],t,'right')-1
        source[:,j]=a[k,1]
        for bit,c in enumerate((2,3)):
            active=(k>=0)&(a[k,c]>0)
            pos=a[a[:,c]>0,0]
            entering=np.searchsorted(pos,t+STEP,'left')>np.searchsorted(pos,t,'right')
            flags[:,j] |= active.astype('u1')<<bit
            state |= active.astype('u1')<<bit
            state |= entering.astype('u1')<<(bit+2)
    bracket=np.zeros(len(t),bool)
    for j,a in enumerate(cams):
        k=np.searchsorted(a[:,0],t,'right')-1
        ix=np.minimum(k+1,len(a)-1)
        bracket|=known & (a[k,2]>0)&(a[ix,2]>0)&(a[ix,0]>=t+STEP)
    return known,state,source,flags,bracket


def segments(cams):
    for topic,col in [('alarm',2),('person',3)]:
        pairs=np.logical_or(cams[0][:,col],cams[1][:,col])
        for flag,positions in groupby(range(len(pairs)),lambda i:pairs[i]):
            if not flag:continue
            group=list(positions)
            seq=int(cams[0][group[0],1])
            t,j=min((int(cam[group[0],0]),j) for j,cam in enumerate(cams) if cam[group[0],col])
            yield topic,seq,len(group),t,j


def join(name,start,end,signals,result,cams,truth,chains):
    known,state,source,flags,bracket=truth
    alarm=(state&1)>0
    person=(state&2)>0
    danger=(state&5)>0
    hazard=(state&10)>0
    exact=((state&4)>0)|((state&8)>0)
    raw=signals[0]
    receipt={x[0]:x for x in raw}
    all_ticks=np.arange(start,end,MS,dtype='i8')
    carry=result['local']==2
    base=result['local']==1
    rows=[]
    for mode,active in (('strict',base),('carry',carry),('dual',base|carry)):
        valid=active&known
        count=lambda mask:int(np.count_nonzero(valid&mask))
        rows.append(dict(test=name,mode=mode,opportunities=int(active.sum()),assessed=int(valid.sum()),
             outside=int((active&~known).sum()),alarm_at_start=count(alarm),person_at_start=count(person),
             alarm_in_cycle=count(danger),person_in_cycle=count(hazard),
             next_sample_in_cycle=count(exact),newly_visible=count(danger&~alarm),bracket=count(bracket),
             before_first_warning=count(result['before']),risk_before_warning=count(result['before']&danger),
             unique_receipts=len(set(result['ids'][active])),phase0_risk=int((valid&danger)[::20].sum())))
    items=[]
    alerts=signals[1]
    for m in np.flatnonzero(base|carry):
        t=int(all_ticks[m])
        seq=int(result['ids'][m]);q=receipt[seq]
        require(q[1]<=t and q[3]>=t+STEP and q[4] and not q[5],'stale receipt')
        j=np.searchsorted(alerts,t,side='right')
        lag=None if j==len(alerts) else float(alerts[j]-t)/MS
        later=[int(source[m,h]) for h in (0,1) if flags[m,h]&1]
        first_stamp=min([int(cams[h][source[m,h]-4473,0]) for h in (0,1) if flags[m,h]&1],default=None)
        if later:require(min(later)>seq,'same or earlier image already positive')
        items.append(dict(test=name,ms=int(m),phase=int(m%20),seq=seq,new=int(base[m]),
            source_ns=q[2],ready_ns=q[1],decision_ns=t,expiry_ns=q[3],age_ms=(t-q[2])/MS,
            next_notice_ms=lag,source_lead_ms=None if first_stamp is None else (t-first_stamp)/MS,
            bracket=int(bracket[m]),before_first_warning=int(result['before'][m]),assessed=int(known[m]),
            video0_seq=int(source[m,0]),video2_seq=int(source[m,1]),
            video0_alarm=int(flags[m,0]&1) if known[m] else None,
            video2_alarm=int(flags[m,1]&1) if known[m] else None,
            alarm_in_cycle=int(danger[m]) if known[m] else None,person_in_cycle=int(hazard[m]) if known[m] else None,
            positive_mark_in_cycle=int(exact[m]) if known[m] else None))
    # For each reference onset, count decisions in force at that instant, before that mark could arrive.
    positive=[]
    for kind,seq,n,ts,j in segments(cams):
        at=(all_ticks<=ts)&(all_ticks+STEP>ts)
        require(at.sum()==20,'phase coverage')
        q=receipt.get(seq)
        notice_index=np.searchsorted(signals[1],ts)
        next_notice=signals[1][notice_index] if notice_index<len(signals[1]) else end
        delayed=(all_ticks>=ts)&(all_ticks<next_notice)&danger
        positive.append(dict(after_onset_base=int((delayed&base).sum()),after_onset_carry=int((delayed&carry).sum()),
            test=name,kind=kind,seq=seq,frames=n,source_ns=ts,camera=fresh.f.CAMS[j],
            skipped=int(q is None),full_risk=None if q is None else int(q[5]),
            strict_phases=int((at&base).sum()),extra_phases=int((at&carry).sum()),
            dual_phases=int((at&(base|carry)).sum()),blank_phases=int((at&(result['blank']>0)).sum())))
    chain_rows=[]
    for what in ('local','blank'):
        these=[c for c in chains if c['mode']==what]
        v=result[what]
        bridges=sum(c['receipts']-1 for c in these)
        require(bridges+len(these)==int((v==1).sum()),'double consumption')
        chain_rows.append(dict(test=name,mode=what,ticks=len(v),receipts=int((v==1).sum()),
            held=int((v==2).sum()),chains=len(these),bridges=bridges,
            longest_ms=max((c['covered_ms'] for c in these),default=0),
            two_seconds=sum(c['covered_ms']>=2000 for c in these),
            continuous_phases=sum(int(np.all(v[k::20])) for k in range(20))))
    return rows,items,positive,chain_rows


def run(out):
    start,end,tapes,strict=prepare()
    out.mkdir(parents=True,exist_ok=True)
    panels={}
    masks={}
    probes=[]
    for name,signals in tapes.items():
        result=evaluate(start,end,signals)
        require(np.array_equal(result['strict']>0,strict[name]),'historical strict opportunity')
        panels[name]=(result,uninterrupted(result))
        probes.extend(adapter(name,result))
        for k,v in result.items():masks[name+'_'+k]=v
    positive=synthetic()
    # Persist decision masks before reading dense references. Their values never enter the lease.
    np.savez_compressed(out/'判定.npz',origin_ns=np.int64(start),**masks)
    cams=labels()
    truth=targets(np.arange(start,end,MS,dtype=np.int64),cams)
    risks=[];chosen=[];onsets=[];cadence=[]
    for key,(result,chains) in panels.items():
        r,e,s,c=join(key,start,end,tapes[key],result,cams,truth,chains)
        risks.extend(r);chosen.extend(e);onsets.extend(s);cadence.extend(c)
    marks={(r['test'],r['ms'],r['seq']):r for r in chosen if not r['new']}
    require(len(marks)==len(probes),'probe count')
    for p in probes:
        mark=marks[p['test'],p['ms'],p['sequence']]
        p.update(alarm=mark['alarm_in_cycle'],person=mark['person_in_cycle'],bracket=mark['bracket'])
    for filename,rows in [('图内复核',probes),('时效',cadence),('风险',risks),('候选拍',chosen),('边沿',onsets),('正对照',positive)]:
        table(out/(filename+'.csv'),rows)
    info=dict(vision=PIN,V10=REF,interval_ms=(end-start)/MS,duration=len(truth[0]),
              clocks=len(tapes),without_independent_proof=sum(int(b[0]['latched'].sum()) for b in panels.values()),
              checks=len(positive),active_controls=sum(x['active_before_fault'] for x in positive),
              risks=risks,timing=cadence)
    for c in cadence:
        if c['mode']=='blank':print(c['test'],c['receipts'],c['held'],c['bridges'],c['longest_ms'])
    for q in risks:
        if q['mode']=='carry':print(q['test'],q['opportunities'],q['alarm_at_start'],q['alarm_in_cycle'],q['person_in_cycle'],q['before_first_warning'])
    write(out/'统计.json',info)
    from .clock_report import report
    with (out/'双速率复验.md').open('x') as f:f.write(report(info,probes,chosen,onsets,positive))
    print('Graph extensions',len(probes),sum(x['bracket'] for x in probes))
    print('4496',[(q['test'],q['after_onset_base'],q['after_onset_carry']) for q in onsets if q['seq']==4496 and q['kind']=='alarm'])


if __name__=='__main__':
    def offline(event,args):
        if event in ('socket.connect','socket.sendto','socket.getaddrinfo'):raise RuntimeError('offline only')
    sys.addaudithook(offline)
    run(Path(sys.argv[1]))
