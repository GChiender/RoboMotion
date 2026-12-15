"""Exact joint availability over all integer-nanosecond translations of the control grid."""
from collections import Counter
from .budget import CALL

def coverage(items,tick=CALL):
    if type(tick) is not int or tick<=0 or not items:raise ValueError('empty or invalid period')
    events=Counter({0:0,tick:0})
    def interval(a,b):
        events[a]+=1;events[b]-=1
    for ready,deadline in items:
        if type(ready) is not int or type(deadline) is not int:raise ValueError('integer ns')
        gap=deadline-ready
        if gap<0:interval(0,tick)
        elif gap<tick-1:
            # Expired iff (deadline + phase) % tick > gap.
            a=(gap+1-deadline)%tick
            b=a+tick-1-gap
            interval(a,min(b,tick))
            if b>tick:interval(0,b-tick)
    rows=[];missing=0;prev=0
    for x,change in sorted(events.items()):
        if x!=prev:rows.append((prev,x,missing))
        missing+=change
        prev=x
    if missing:raise ValueError('unbalanced intervals')
    return rows
