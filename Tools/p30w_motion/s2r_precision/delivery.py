"""Pure offline diagnostics. No motion output or live receiver."""
from s2r_async.lease import MS,STEP,TTL
from s2r_async.clock_wire import CAP
from bisect import bisect_right

def combine(primary,secondary):
    """Replay host arrivals. The final digest audit is offline and cannot gate a past decision."""
    seen={}; kept=[]; duplicates=late=0
    for row in sorted(primary+secondary,key=lambda r:r[1]):
        t,_,fingerprint,*_=row
        if t in seen:
            if fingerprint!=seen[t]:raise ValueError('payload disagreement')
            duplicates+=1
            continue
        seen[t]=fingerprint
        if kept and kept[-1][0]>=t:
            late+=1
            continue
        kept.append(row)
    return kept,duplicates,late

def link(rows,t,rx,cap):
    ts,hs=rows
    i=min(bisect_right(ts,t),bisect_right(hs,rx))-1
    return i, (i>0 and t-ts[i]<=cap and 0<ts[i]-ts[i-1]<=cap and 0<hs[i]-hs[i-1]<=20*MS)

def margin(old_stamp,err,ready):
    return old_stamp-err+TTL-ready-STEP

def runs(ok,connect):
    if len(connect)!=max(0,len(ok)-1):raise ValueError('shape')
    out=[];start=None
    for i,good in enumerate(ok):
        if start is not None and (not good or not connect[i-1]):
            out.append((start,i-1));start=None
        if good and start is None:start=i
    if start is not None:out.append((start,len(ok)-1))
    return out

def wait(start,limit,available):
    if start>limit:raise ValueError("window")
    for t in range(start,limit+1):
        if available(t):return t,True
    return limit,False
