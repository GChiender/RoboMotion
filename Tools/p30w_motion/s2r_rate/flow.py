"""Counterfactual FIFO simulation. No device, agent or inference connection."""
from s2r_linkbudget.budget import CALL

def pipeline(stream,slots,tail):
    if type(slots)!=int or not 1<=slots<=4 or type(tail)!=int or tail<0:raise ValueError("invalid resources")
    rx=None
    free=[-10**18]*slots
    handoff=commit=-10**18
    for at,cost in stream:
        if type(at)!=int or type(cost)!=int or cost<=0:raise ValueError("invalid units")
        rx=at if rx is None else max(at,rx)
        lane=free.index(min(free))
        start=max(rx,free[lane])
        free[lane]=start+cost
        handoff=max(free[lane],handoff)+tail
        commit=max(handoff,commit+CALL)
        yield lane,start,free[lane],commit
    if rx is None:raise ValueError("empty input")
