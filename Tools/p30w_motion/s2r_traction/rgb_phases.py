"""Virtual 20 ms polling across every integer-millisecond phase. No future releases."""
import csv,json,sys
from pathlib import Path
import numpy as np
from s2r_rgb.inputs import require,write,sha,jsonl
from s2r_recheck.rgb_report import csv_write
from .rgb_gate import Gate,METHODS,STEP,MS,TTL
from .rgb_source import TAGS


def phase(rows,events,tag,method,offset):
    base=rows[0]['ready_ns']+offset*MS
    gate=Gate(rows,method,events)
    n=(rows[-1]['ready_ns']-base+STEP-1)//STEP+1
    data=np.zeros((n,8),np.int64)
    for i in range(n):
        now=base+i*STEP
        e=gate.tick(now)
        instant=bool(e['full'] and not e['issues'] and not e['alerts'] and not e['block'] and not e['person'])
        data[i]=[now,e['batch'],e['age_ns'],len(e['full']),len(e['alerts']),len(e['telemetry']),e['admit'],instant]
    require(gate.i==len(rows) and gate.j==len(gate.alarms) and gate.k==len(events),'incomplete')
    stopping=int(np.flatnonzero(data[:,6]==0)[0])
    grants=data[:,6]>0
    ready=(data[:,3]>0)
    overlap=grants & (data[:,2]+STEP>TTL)
    # A phase represents the replay of a single fresh mission. No reset on new good data.
    summary=dict(tag=tag,method=method,phase_ms=offset,start_ns=base,ticks=n,full=int(data[:,3].sum()),
        first_positive_views=int(data[:,4].sum()),telemetry=int(data[:,5].sum()),
        eligible=int(grants.sum()),after_stop=int(grants[stopping:].sum()),veto_ms=stopping*20,
        reused=int((grants & ~ready).sum()),overlap=int(overlap.sum()),
        strictly_local=int(data[:,7].sum()) if method=='early' else None)
    return summary,data


def summarize(folder):
    with (folder/'faults.csv').open(encoding='utf-8-sig') as f:
        events=[(int(e['at_ns']),e['kind']) for e in csv.DictReader(f)]
    stats=[]
    table={}
    by_phase={}
    for tag in TAGS:
        rows=jsonl(folder/(tag+'.jsonl'))
        for method in METHODS:
            for offset in range(20):
                row,z=phase(rows,events,tag,method,offset)
                stats.append(row)
                by_phase[f'{tag}_{method}_{offset}']=z
            group=stats[-20:]
            table[tag+'_'+method]={k:int(sum(r[k] for r in group)) for k in
                ['ticks','eligible','reused','overlap','after_stop']}
            if method=='early':
                count=sum(r['strictly_local'] for r in group)
                table[tag+'_'+method]['possible_single_tick']=count
            table[tag+'_'+method]['eligible_two_ticks']=sum(r['eligible']>=2 for r in group)
    with (folder/'poll.npz').open('xb') as f:np.savez_compressed(f,**by_phase)
    csv_write(folder/'phases.csv',stats)
    write(folder/'phase.json',dict(stats=table,script=sha(Path(__file__)),
               columns=['now_ns','batch','age_plus_uncertainty_ns','full_count','first_alarm_views',
                        'telemetry_events','gate_ok','local_without_latch_early_only']))
    print(table)


if __name__=='__main__':summarize(Path(sys.argv[1]))
