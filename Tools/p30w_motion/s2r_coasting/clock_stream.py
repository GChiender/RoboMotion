"""Run all 20 phases without reading evaluation labels or fixed future decisions."""
from pathlib import Path
import json
import numpy as np
from s2r_rgb.inputs import sha,require,jsonl
from s2r_coast import fresh
from s2r_coast.fresh_audit import audit
from .vision import PREV,evidence,faults,rolling
from .clock import Lease,MS,STEP,TTL

ROOT=Path(__file__).resolve().parents[3]
ARC=ROOT/'unit_tests/task_p30w_s2r_coasting/vision'
PIN='70acad8d14107e635af24f9d1c3f100a9835b361ba3f1622d31b39c371a44364'


def prepare():
    manifest=ARC/'SHA256SUMS'
    require(sha(manifest)==PIN,'frozen evidence')
    pins={k:h for h,k in (s.split('  ',1) for s in manifest.read_text().splitlines())}
    def verify(p):
        require(sha(p)==pins[p.relative_to(ROOT).as_posix()],'digest')
        return p
    summary=json.loads(verify(ARC/'正式/核验.json').read_bytes())
    verify(Path(evidence.__code__.co_filename))
    observed=fresh.clocks()
    start=min(v['host_ns'] for v in observed[0])
    end=max(v['host_ns'] for v in observed[-1])+TTL
    defects=faults(start,end)
    signals={}
    strict={}
    with np.load(verify(ARC/'正式/相位.npz'),allow_pickle=False) as z:
        for prefix in ('prior','tap'):
            for arm in fresh.ARMS:
                name=prefix+'_'+arm
                source=PREV/'正式/耗时' if prefix=='prior' else ARC/'正式/推理'
                path=source/(arm+'.jsonl')
                require(sha(path)==summary['source'][name],'stored results')
                raw=jsonl(path)
                audit(raw,observed,*arm.split('_'))
                notes=[] if prefix=='prior' else jsonl(verify(source/(arm+'_tap.jsonl')))
                _,warnings,drops,rows=evidence(raw,notes,observed)
                deliveries=[(q['sequence'],q['done_ns'],q['source_ns'],q['expiry_ns'],
                             bool(q['eligible']),bool(q['full_warning'] or q['full_person']))
                             for q in rows if q['done_ns'] is not None]
                positives=[t for t,seq,expiry,a,b,kind,side in warnings if a or b]
                bad=sorted(t for t,k in defects+drops)
                require(all(a[1]<b[1] for a,b in zip(deliveries,deliveries[1:])) and positives==sorted(positives),
                        'arrival order')
                signals[name]=(deliveries,positives,bad)
                strict[name]=(z[name]&4)>0
    return start,end,signals,strict


def evaluate(start,end,tape):
    """One phase is a whole trajectory. Diagnostic local resets occur at new deliveries only."""
    delivered,positives,defects=tape
    n=len(range(start,end,MS))
    local=np.zeros(n,dtype=np.uint8)
    blank=np.zeros(n,dtype=np.uint8)
    base=np.zeros(n,dtype=np.uint8)
    strict=np.zeros(n,dtype=np.uint8)
    ids=np.full(n,-1,dtype=np.int32)
    latched=np.zeros(n,dtype=np.uint8)
    before_alarm=np.zeros(n,dtype=bool)
    for phase in range(20):
        i=j=k=0
        normal=Lease();timing=Lease()
        strict_normal=Lease(True);strict_timing=Lease(True)
        real=Lease()
        seen=False
        for m in range(phase,n,20):
            tick=start+m*MS
            last=i
            while i<len(delivered) and delivered[i][1]<=tick:i+=1
            batch=delivered[last:i]
            clean=[(*item[:-1],False) for item in batch]
            prior=j
            while j<len(positives) and positives[j]<=tick:j+=1
            alarm=j!=prior
            seen|=alarm
            before_alarm[m]=not seen
            old=k
            while k<len(defects) and defects[k]<=tick:k+=1
            stop=k!=old
            latched[m]=real.sample(tick,batch,alarm=alarm,fault=stop,proof=None)
            local[m]=normal.sample(tick,batch,alarm=alarm,fault=stop,new_trial=bool(batch))
            blank[m]=timing.sample(tick,clean,fault=stop,new_trial=bool(batch))
            base[m]=strict_normal.sample(tick,batch,alarm=alarm,fault=stop,new_trial=bool(batch))
            strict[m]=strict_timing.sample(tick,clean,fault=stop,new_trial=bool(batch))
            if timing.active:ids[m]=timing.seq
            require(not ((stop or alarm) and local[m]),'observed fault allowed')
            require(not latched[m] and (not local[m] or blank[m]==local[m])
                    and base[m]==int(local[m]==1) and strict[m]==int(blank[m]==1),'decision invariant')
            if blank[m]==2:
                require(m>=20 and ids[m]==ids[m-20] and not batch,'receipt counted twice')
    return dict(local=local,blank=blank,base=base,strict=strict,ids=ids,before=before_alarm,latched=latched)


def uninterrupted(out):
    """Active-at-first-receipt challenges. No resets after the chosen receipt."""
    actions=out['blank']
    codes=out['ids']
    chains=[]
    for k in range(20):
        for mode in ('local','blank'):
            v=out[mode][k::20]
            keys=codes[k::20]
            active=v!=0
            edges=np.diff(np.r_[0,active,0])
            for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
                require(v[a]==1 and len(set(keys[a:b]))==np.count_nonzero(v[a:b]==1),'repeated credential')
                chains.append(dict(mode=mode,phase=k,first_ms=k+20*int(a),first=int(keys[a]),last=int(keys[b-1]),
                    receipts=int(np.count_nonzero(v[a:b]==1)),cycles=int(b-a),covered_ms=int((b-a)*20)))
    return chains


def synthetic():
    """Points on the same 100 ms schedule. Idealized arrivals are not measured P30W frames."""
    stats=[]
    for age in [130,131,132,150,230,231]:
        for phase in range(20):
            for case in ('normal','silent','disconnect','late_alarm','duplicate','skip','missing_clear'):
                strict=Lease(True)
                gate=Lease()
                expire=None
                held=0
                point=None
                accepted=0
                for t in range(0,3200,20):
                    t_ns=(t+phase)*MS
                    bad=t==2500
                    batch=[]
                    if t%100==0 and not (case=='silent' and bad):
                        seq=t//100+int(bad and case=='skip')-int(bad and case=='duplicate')
                        src=(t-age)*MS
                        batch=[(seq,t*MS,src,src+TTL,True,False)]
                    args=dict(alarm=bad and case=='late_alarm',connected=not(bad and case=='disconnect'),
                              proof=None if bad and case=='missing_clear' else True)
                    result=gate.sample(t_ns,batch,**args)
                    other=strict.sample(t_ns,batch,**args)
                    if not result and expire is None:expire=t+phase
                    require(not (expire is not None and result),'unauthorized restart')
                    if t>=20:require(not other,'strict reuse')
                    accepted+=int(result==1)
                    held+=int(result==2)
                    if t==2480:point=int(result!=0)
                    if t>=2500 and case not in ('normal','silent'):require(not result,'fault')
                if age<=131:
                    require(point and ((expire is None)==(case=='normal')),'continuation discriminator')
                if age==132 and phase==19:require(expire==99,'exact deadline')
                stats.append(dict(age_ms=age,phase=phase,case=case,receipts=accepted,carry=held,
                                  first_stop_ms=expire,active_before_fault=point,restarts=0))
    return stats


def adapter(name,result):
    """Paired in-memory probes only. Every extension is checked before seeing any dense label."""
    from contextlib import closing
    from patrol30.dispatch import Dispatch
    paired=[]
    for tick in np.flatnonzero(result['local']==2):
        k=int(tick)
        seq=int(result['ids'][k])
        require(k>=20 and k+20<len(result['ids']) and result['ids'][k-20]==seq, 'same lease')
        row=dict(test=name,ms=k,phase=k%20,sequence=seq)
        for mode in ('base','local'):
            actions=result[mode][k-20:k+21:20]
            require(len(actions)==3 and actions[0]==1 and actions[2]==0,'changed extension shape')
            with closing(Dispatch('clock',':memory:')) as graph:
                require(graph.tick(0,True,clearance_confirmed=True)['status']=='QUEUED','probe initialization')
                for i,request in enumerate(actions):
                    valid=bool(request)
                    state=graph.tick(200+20*i,i==0,healthy=valid,visible=valid,clearance_confirmed=True)
                    require(state['permit']==valid,'graph disagreement')
                    if i==1:row[mode]=state['status']
                    if i==2:require(not state['permit'] and 'STOP' in state['effects'],'expired continuation')
        paired.append(row)
    return paired
