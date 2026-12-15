"""Integer timing primitives. First-stage positives never clear an observation."""
from s2r_async.lease import STEP,MS,TTL

def tick(ns,ref):
    return ns+(ref-ns)%STEP

def onsets(bits):
    return [i for i in range(1,len(bits)) if bits[i] and not bits[i-1]]

def adjust(start,prev,rx,ready,early,pc):
    if pc not in (80,100) or ready<=rx or any(not rx<=t<=ready for t,_,_ in early):
        raise ValueError('bad processing timeline')
    def at(t):return max(start,prev)+((t-rx)*pc+99)//100
    return at(ready),[[at(t),who,cam] for t,who,cam in early]
def ceiling(deadline,start):
    return deadline-start-STEP
