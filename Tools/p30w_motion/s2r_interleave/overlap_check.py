"""Measure worker intervals without assuming two independent GPUs."""
from collections import Counter


def concurrency(intervals):
    changes=Counter()
    for begin,end in intervals:
        if type(begin)!=int or type(end)!=int or end<=begin:
            raise ValueError('invalid interval')
        changes[begin]+=1
        changes[end]-=1
    prev=busy=overlap=0
    for edge,step in sorted(changes.items()):
        if busy==2:overlap+=edge-prev
        busy+=step
        if not 0<=busy<=2:
            raise ValueError('more than two workers')
        prev=edge
    return overlap

def chain(due,submit,begin,feature,post,finish):
    if (not all(type(x)==int for x in (due,submit,begin,feature,post,finish)) or
            not due<=submit<=begin<feature<=post<finish):
        raise ValueError('event order')
    return dict(service_ns=finish-begin,wait_ns=begin-submit,
                latency_ns=finish-submit,due_latency_ns=finish-due)
