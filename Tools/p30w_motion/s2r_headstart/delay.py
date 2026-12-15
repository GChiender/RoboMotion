"""Controlled interruption of ordered delivery, only in simulated rooms."""
from bisect import bisect_left
def profile(mode,arrivals,durations):
    if mode not in ('ahead','stall') or not arrivals or len(arrivals)!=len(durations) or any(
        type(n)!=int or n<=0 for n in [*arrivals,*durations]) or any(x>=y for x,y in zip(arrivals,arrivals[1:])):
        raise ValueError('invalid delivery series')
    result=list(durations)
    if mode=='stall':
        i=bisect_left(arrivals,45_000_000_000)
        if i==len(result):raise ValueError('episode too short for test')
        result[i]+=260_000_000
    return result
