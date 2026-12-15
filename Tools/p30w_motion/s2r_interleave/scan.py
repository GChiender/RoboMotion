"""Sensitivity of pre-recorded elapsed time sequences. Never used to relax monitor."""
import sys
from pathlib import Path
import numpy as np
from .clock import trace,STRIDES,observations,MS,WARM,CALL,TTL,require
from s2r_camloop.report import save

def jitter(arm,frames,costs):
    f=np.array(frames,dtype=np.int64)
    prior=np.r_[WARM,f[:-1,1]-f[:-1,4]]
    ticks=np.arange(len(f))*CALL
    for i in range(len(costs)):
        offset=np.resize(costs[i:]+costs[:i],len(f))
        commit=np.maximum.accumulate(f[:,5]+offset-ticks)+ticks
        gap=(prior+TTL)//CALL*CALL-commit
        worst=prior+TTL-CALL-commit
        yield dict(arm=arm,offset=i,late=int((gap<0).sum()),initial=int(gap[0]<0),
            first576=int((gap[:576]<0).sum()),min_ns=int(gap.min()),all_phase_min_ns=int(worst[1:].min()),
            all_phase_fail=int((worst[1:]<0).sum()))

def stats(arm,a):
    for label,block in [('576',a[:576]),('total',a)]:
        bad=[r for r in block if r['late']]
        x=[r['latency_ns'] for r in block]
        yield dict(arm=arm,scope=label,count=len(block),late=len(bad),first_ms=bad[0]['deadline_ns']//MS if bad else '',
            first_seq=bad[0]['seq'] if bad else '',first_delay_ns=-bad[0]['slack_ns'] if bad else '',
            p50_ms=round(float(np.median(x))/MS,4),p95_ms=round(float(np.percentile(x,95))/MS,4),
            max_ns=max(x),min_ns=min(z['slack_ns'] for z in block),ordered_wait=max(z['commit_ns']-z['ready_ns'] for z in block))
def run(dest):
    dest.mkdir()
    grid=[];phases=[];summary=[]
    for arm,k in STRIDES.items():
        frames=observations(k,None)
        a=trace(arm)
        save(dest,arm,a)
        summary.extend(stats(arm,a))
        tests=list(jitter(arm,frames,[r['latency_ns'] for r in a[:576]]))
        require(tests[0]['late']==sum(r['late'] for r in a),'mismatch')
        for i in range(20):
            slack=[(r['previous_ns']+TTL-i*MS)//CALL*CALL+i*MS-r['commit_ns'] for r in a]
            phases.append(dict(arm=arm,phase_ms=i,late=sum(x<0 for x in slack),initial=int(slack[0]<0),
                first576=sum(x<0 for x in slack[:576]),min_ns=min(slack)))
        grid.extend(tests)
    save(dest,'概览',summary);save(dest,'相移',grid);save(dest,'控制',phases)
if __name__=='__main__':run(Path(sys.argv[1]))
