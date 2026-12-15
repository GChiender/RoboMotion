"""Offline upper bound for two workers at fixed cadence and variable queue times."""
from pathlib import Path
import sys
from .clock import CALL,TTL,MS,HERE,require,END,expiry
from .measured import measurements,stream
from s2r_unified.audit import save
from s2r_linkbudget.phase import coverage

def limits(rows):
    first,*following=rows
    if not following:raise ValueError('too short')
    # Constant transport translates all completions by exactly the same amount.
    delays={a['rx']-a['dq'] for a in rows}
    if len(delays)!=1:raise ValueError('requires constant transfer')
    transfer=delays.pop()
    cap=lambda r: r['prior']+TTL-CALL-r['commit']+transfer
    return cap(first),expiry(first['prior'])-first['commit']+transfer,min(map(cap,following))
def audit(dest):
    dest.mkdir()
    durations=measurements(HERE.parent/'gpu/正式')
    results=[]
    for label,values in durations.items():
        worst=max(values)
        def at(cost):
            return [r for r in stream([worst],2,cost,2,4) if r['rear']<=END]
        frames=at(20)
        initial,locked,steady=limits(frames)
        later=at(25)
        require(limits(later)==(initial,locked,steady) and
                all(b['commit']-a['commit']==5*MS for a,b in zip(frames,later,strict=True)),'translation')
        for tx in (None,10,15,20,25,30):
            series=at(tx)
            first=series[0];sub=series[1:]
            spans=coverage([(v['commit'],v['prior']+TTL) for v in sub])
            source=at(None)
            d=[x['rx']-x['dq'] for x in source]
            results.append(dict(arm=label,tx=tx or 'D',max_service=worst,extra=4*MS,open_all=initial,open_locked=locked,
                next_all=steady,n=len(sub),open=first['use'],late_first=first['late'],
                late_next=sum(r['late'] for r in sub),over_d=sum(ns>steady for ns in d[1:]),
                peak_delay=max(d),worst=min(x['margin_ns'] for x in sub),
                phase_ok_ns=sum(y-x for x,y,n in spans if n==0),max_late=max(n for _,_,n in spans)))
    save(dest,'最慢耗时',results)
if __name__=='__main__':audit(Path(sys.argv[1]))
