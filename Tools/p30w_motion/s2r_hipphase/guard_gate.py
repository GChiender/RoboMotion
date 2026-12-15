from dataclasses import dataclass
import numpy as np
from .guard_depth import observe

@dataclass(frozen=True)
class Frame:
    scope:str
    captured:int
    received:int
    pixels:np.ndarray

def commit(primary,scope,due,mask,records):
    """Per-review veto only. Never grant on a missing or undecided primary."""
    states=[]
    hits=[]
    def result(reason):
        return dict(decision='go' if reason=='clear' else 'hold',reason=reason,
                    readings=','.join(states),hits=sum(hits))
    if type(scope) is not str or not scope.strip() or type(due) is not int or due<60:
        return result('identity')
    if type(records) not in (list,tuple) or len(records)!=3:return result('missing')
    last=-1
    for i,r in enumerate(records):
        if (type(r) is not Frame or type(r.scope) is not str or r.scope!=scope
            or type(r.captured) is not int or r.captured!=due-60+i*20):
            return result('sequence')
        if (type(r.received) is not int or not r.captured<=r.received<=due
            or r.received-r.captured>20 or last>=r.received):
            return result('delivery')
        last=r.received
        state,n=observe(mask,r.pixels)
        states.append(state)
        hits.append(n)
    if type(primary) is not str or primary!='go':return result('primary')
    if 'occupied' in states:return result('occupied')
    return result('unknown' if 'unknown' in states else 'clear')
