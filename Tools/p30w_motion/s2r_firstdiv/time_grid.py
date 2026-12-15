"""Infer only switch timing and output cadence. No fitted trajectory or state feedback."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from s2r_station import lateral_run as lat
from s2r_hipphase.source import read,sha
from s2r_clock.edge import table,write
from s2r_floorframe import clock_b
from s2r_sweep.clock_math import jumps,track,switches
from s2r_contact import policy_clock as timing
from s2r_contact.policy_forecast import shape
from s2r_contact.policy_closed import cycle
from s2r_station.lateral_math import causal_grid
from s2r_cycle.reclock import PHASE
from s2r_rebound.real_run import digest
from .time_math import MS,check,phase,arrival,fire,slot,detected

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_firstdiv/phase'
OLD=ROOT/'unit_tests/task_p30w_s2r_floorframe'
B=OLD/'main'
C=ROOT/'unit_tests/task_p30w_s2r_wheelphase/phase/正式/输入.csv'
PIN='a04f4c579b18cf58e6937fc67e5ca199bb36f18c95cbd72f6136e80c7f9605f4'
GUARD=1450
ARMS=('fixed','history','realtime_label')
LAGS=(0,1400,1450,1500,2000)
def get_cases(files):
    check(sha(OLD/'SHA256SUMS')==PIN,'parent')
    contract=json.loads((B/'指令/方案.json').read_text())
    for f in (timing.BRIDGE,timing.LIB):check(sha(f)==contract['code'][f.name],'native dependency')
    check(timing.prior.CFG['velocity_y_scale']==.4 and timing.prior.CFG['cutoff_value']==.05,'settings')
    r,spans=clock_b.lateral()
    docs={x['clip']:x for x in read(B/'早场/动作.csv')}
    files.update({str(k.relative_to(clock_b.BASE)):h for k,h in clock_b.PINS.items()})
    for name,on,off in spans:
        check((int(docs[name]['on']),int(docs[name]['off']))==(on,off),'B identity')
    k0=spans[1][1]-2620*MS
    t=r['raw_target_send_ns'];m=r['raw_target']
    first=causal_grid(lat.real_extra.opening(t,m,k0)[0],k0)
    check(first==contract['first_ns'],'frozen schedule')
    alt,ai=phase(t,m,spans[0][1])
    # Separate retrospective diagnosis of B01. Neither replaces the frozen B02 origin.
    yield 'B01_alt',r,spans[:1],alt-120*MS,ai-60
    yield 'B02_05',r,spans[1:],first+PHASE,None
    data,fp=lat.load();files.update(fp)
    for row in read(lat.INDEX/'脉冲.csv'):
        if row['clip'] in lat.NAMES:
            raw,a,_=lat.extract(data,row,dict(names=[],params=[]),2620)
            yield row['clip'],raw,[(row['clip'],int(row['start_ns']),int(row['stop_ns']))],int(a['t'][0])+PHASE,None

def opening(r,group,spans,first,idx,out):
    t,m=r['raw_target_send_ns'],r['raw_target']
    for name,on,off in spans:
        cut=on-2620*MS
        h=dict(clip=name,group=group,protocol_cut=cut,alt_cut=on,predicted_grid=first)
        try:h['protocol_first']=causal_grid(lat.real_extra.opening(t,m,cut)[0],cut)+PHASE
        except ValueError as ex:h['protocol_unknown']=str(ex)
        try:h['alt_first'],h['alt_index']=phase(t,m,on)
        except ValueError as ex:h['alt_unknown']=str(ex)
        out['起点'].append(h)
    if idx is None:
        cutoff=spans[0][1]-2620*MS
        # The ordinal is selected using only pre-cut positions recorded before initialization.
        end=t.searchsorted(cutoff)
        start=t.searchsorted(cutoff-1000*MS)
        previous=start+np.flatnonzero(detected(m[start:end])['leg'])[-1]
        idx=previous+10*int(round((first-t[previous])/(20*MS)))
        check(previous<end and idx>=end,'seed age')
    return idx

def align(r,spans,first,idx):
    t,m=r['raw_target_send_ns'],r['raw_target']
    a=first-PHASE
    g=np.arange(a,spans[-1][2]+400*MS,20*MS,dtype='i8').repeat(2)+np.tile([PHASE,10*MS+PHASE],
        len(np.arange(a,spans[-1][2]+400*MS,20*MS,dtype='i8')))
    k=slot(t,g,idx)
    tt=t[k[0]:k[-1]+1];mm=m[k[0]:k[-1]+1]
    check(0<np.diff(tt).min() and np.diff(tt).max()<=4*MS and jumps(mm)==0,'MIT continuity')
    check((mm[:,3::4,4]==mm[:,3:4,4]).all() and np.isin(mm[:,3,4],[3,5]).all(),'mode')
    tracked=track(t,first,g)
    return dict(fixed=g,history=tracked,realtime_label=t[k]),k

def shaping(r,g,lag):
    t,u=r['cmd_t'],r['cmd']
    sample=np.r_[g[0]+np.arange(-300,0)*10*MS,g]
    cmd=dict(cmd_board_ns=t,cmd=u)
    y=shape(cmd,sample,lag,'sync')[300:]
    w,v=cycle(y)
    check(np.array_equal(fire(w,'reset'),v),'frozen fire')
    hits,_,_=arrival(t,u,g,lag*1000)
    return y,w,v,hits

def timeline(r,group,spans,clocks,k,out):
    t,m=r['raw_target_send_ns'],r['raw_target'];ct,c=r['cmd_t'],r['cmd']
    g=clocks['fixed'];pub=t[k]
    d=detected(m)
    active=m[k,3,4]==3
    index=d['leg'][k]
    shifted=(d['leg']|d['wheel']).copy()
    shifted[k]=False
    check(not shifted[k[0]:k[-1]+1].any(),'off-phase position/velocity')
    check(np.array_equal(active,(m[k,3,4]==3)),'flags')
    output={(arm,lag):shaping(r,g0,lag) for arm,g0 in clocks.items() for lag in LAGS}
    y,w,v,base=output['fixed',GUARD]
    ref={x['clip']:x for x in read(B/'指令/模式.csv') if x['method']=='policy'}
    c_ref={x['clip']:x for x in read(C)}
    onsets,ends=switches(m)
    ix=[]
    for name,on,off in spans:
        aa=onsets[(t[onsets]>=on)&(t[onsets]<off)]
        check(len(aa)==1,'need one entrance')
        enter=aa[0];leave=ends[ends>enter][0]
        i,j=k.searchsorted([enter,leave])
        check((k[i],k[j])==(enter,leave),'switch off phase')
        ix.append((name,on,off,i,j))
    # Continuous audit for the entire schedule, including the gaps between episodes.
    out['整组'].append(dict(group=group,ticks=len(g),first=g[0],last=g[-1],mit_packets=k[-1]-k[0]+1,
        max_clock_us=abs(g-pub).max()/1000,visible=index.sum(),scheduled=v.sum(),count_phase=np.sum(v!=index),
        mode_different=np.sum(w!=active),observed_events=digest(k,pub,m[k]),selected=digest(g,base,y)))
    for i in range(len(g)):
        out['逐拍'].append(dict(group=group,num=i,nominal=g[i],prior=clocks['history'][i],mit=pub[i],packet=k[i],
                 heart=int(m[k[i],0,6]),cmd=ct[base[i]],observed_cmd=ct[output['realtime_label',GUARD][3][i]],
                 cmd_y=c[base[i],1],shaped_y=y[i,1],margin=np.sum(y[i]**2)-.05,
                 walking=int(w[i]),measured=int(active[i]),fire=int(v[i]),leg=int(index[i]),
                 wheel=int(d['wheel'][k[i]]),ff=int(d['ff'][k[i]]),ff_only=int(d['ff_only'][k[i]])))
    for name,on,off,i,j in ix:
        keep=(pub>=on-120*MS)&(pub<off+400*MS)
        aa,bb=np.flatnonzero(keep)[[0,-1]]
        check(aa<i<j<=bb,'coverage')
        before=t.searchsorted(on-120*MS);after=t.searchsorted(off+400*MS)
        take=slice(before,after)
        shift=np.arange(before,after)%5!=k[0]%5
        counts={field:int(np.count_nonzero(mask[take])) for field,mask in d.items() if field!='mit_count'}
        out['时序'].append(dict(clip=name,group=group,on=on,off=off,start=pub[i],stop=pub[j],
             hi=pub[bb],lo=pub[aa],ticks=keep.sum(),packets=after-before,**counts,
             off_grid=(d['changed'][take]&shift).sum(),other_ff=(d['ff_only'][take]&shift).sum(),
             max_ms=np.diff(t[before:after]).max()/MS,min_ms=np.diff(t[before:after]).min()/MS,
             max_skew_us=max(abs(g[keep]-pub[keep]))/1000,
             history_skew_us=max(abs(clocks['history'][keep]-pub[keep]))/1000,
             signed_start_ms=(g[i]-pub[i])/MS,signed_stop_ms=(g[j]-pub[j])/MS))
        for tag,n in [('enter',i),('exit',j)]:
            a,b=n-12,n+13
            check(0<=a<n<b<=len(g),'short window')
            before=np.flatnonzero(index[:n])[-1];after=n+1+np.flatnonzero(index[n+1:])[0]
            out['换拍'].append(dict(clip=name,edge=tag,mit=pub[n],previous=pub[before],following=pub[after],
                 since_packets=k[n]-k[before],until_packets=k[after]-k[n],since_ms=(pub[n]-pub[before])/MS,
                 until_ms=(pub[after]-pub[n])/MS,mid=int(n-before==1),
                 leg=int(index[n]),axes=int(d['mit_count'][k[n]]),computed_margin=np.sum(y[n]**2)-.05,
                 prior_margin=np.sum(y[n-1]**2)-.05,
                 **{mode+'_miss':np.sum(index[a:b]!=fire(w,mode)[a:b]) for mode in ('reset','even','extra')}))
        for arm,clock in clocks.items():
            for lag in LAGS:
                profile,mode,ready,selected=output[arm,lag]
                diff=np.any(c[selected]!=c[base],axis=1)
                a=1+np.flatnonzero(~mode[:-1]&mode[1:])
                a=a[(g[a]>=on-120*MS)&(g[a]<off)]
                e=1+np.flatnonzero(mode[:-1]&~mode[1:])
                use=len(a)==1 and np.any(e>a[0])
                if use:f=a[0];h=e[e>f][0]
                _,lo,hi=arrival(ct,c,clock[keep],lag*1000)
                row=dict(clip=name,clock=arm,guard_us=lag,entries=len(a),pred_on=clock[f] if use else None,
                    pred_off=clock[h] if use else None,
                    delta_on_ms=(clock[f]-pub[i])/MS if use else None,
                    delta_off_ms=(clock[h]-pub[j])/MS if use else None,
                    enter_tick=f-i if use else None,exit_tick=h-j if use else None,
                    offset_min_ns=lo,offset_max_ns=hi,select_count=keep.sum(),index_diff=((base!=selected)&keep).sum(),
                    value_diff=(diff&keep).sum(),profile_diff=((profile!=y).any(1)&keep).sum(),
                    largest=np.abs(profile[keep]-y[keep]).max(),mode_error=((mode!=active)&keep).sum(),
                    fire_error=((ready!=index)&keep).sum(),
                    miss_reset=((fire(mode,'reset')!=index)&keep).sum(),
                    miss_even=((fire(mode,'even')!=index)&keep).sum(),
                    miss_extra=((fire(mode,'extra')!=index)&keep).sum())
                if arm=='fixed' and lag==GUARD:
                    if name in ref:
                        z=ref[name]
                        check(list(map(int,[z[k] for k in ('real_start','real_stop','pred_start','pred_stop')]))==
                              [pub[i],pub[j],clock[f],clock[h]],'B73 switch')
                    if name in c_ref:
                        z=c_ref[name]
                        check(int(z['real'])==pub[i] and int(z['sim'])==clock[f],'C71 switch')
                if lag==GUARD:
                    for m0 in np.flatnonzero(diff&keep):
                        out['换值'].append(dict(clip=name,clock=arm,num=m0,nominal=g[m0],prior=clock[m0],
                            cmd_fixed=ct[base[m0]],cmd_variant=ct[selected[m0]],fixed_y=c[base[m0],1],
                            variant_y=c[selected[m0],1],mode_error=int(mode[m0]!=active[m0])))
                out['取样'].append(row)
    return ix

def run(dest):
    out={name:[] for name in ('起点','整组','逐拍','时序','换拍','取样','换值')}
    files={}
    with patch.object(timing,'WORK',HERE):
        for group,r,spans,first,idx in get_cases(files):
            idx=opening(r,group,spans,first,idx,out)
            clocks,k=align(r,spans,first,idx)
            timeline(r,group,spans,clocks,k,out)
            print(group,out['整组'][-1],flush=True)
    dest.mkdir()
    for name,items in out.items():
        if items:table(dest/(name+'.csv'),items)
    write(dest/'时钟.json',dict(parent=PIN,inputs=files,
        prior={str(f.relative_to(ROOT)):sha(f) for f in (C,B/'指令/模式.csv',B/'指令/方案.json',B/'早场/动作.csv',
            timing.BRIDGE,Path(lat.__file__),Path(timing.__file__),Path(__file__),Path(__file__).with_name('time_math.py'),HERE/'plan.md')},
        lib=sha(timing.LIB),rows={k:len(v) for k,v in out.items()}))
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
