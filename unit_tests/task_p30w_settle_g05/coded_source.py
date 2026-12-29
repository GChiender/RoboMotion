"""Proposed G05 fixed commands only. Reject ambiguity, never quantize arbitrary velocities."""
from collections import deque
from hashlib import sha256
import sys
import numpy as np
import mid_contract as contract
from measure import ROOT,tl

def integer(x):
    return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_))

class Stream:
    """A one-episode 19-tap FIR. Require a fresh instance after any discontinuity."""
    def __init__(self,c):
        self.expected=contract.source(c)
        self.next=0
        self.fault=False
        self.history=deque(maxlen=len(contract.KERNEL))
    def push(self,level,tick):
        if (self.fault or not integer(tick) or tick!=self.next or tick>=len(self.expected)
            or not integer(level) or level!=self.expected[tick]):
            self.fault=True
            raise ValueError('invalid code, ordering, or episode boundary')
        self.history.append(level)
        buf=np.zeros(len(contract.KERNEL))
        buf[:len(self.history)]=self.history
        self.next+=1
        return np.convolve(buf,contract.KERNEL)[len(self.history)-1]*contract.MID
    def complete(self):
        return not self.fault and self.next==len(self.expected)

def verified(c,raw,shadow):
    # A recording has to agree with a listed representation as a WHOLE.
    # A value that is merely close to a code is not a diagnostic copy.
    expected=contract.require(c,raw,shadow)
    b=Stream(c)
    v=np.array([b.push(z,t) for t,z in enumerate(raw)])
    if not b.complete() or not np.array_equal(v,expected):
        raise ValueError('reconstruction mismatch')
    return v

def certify(path):
    groups=[]
    for i,c in enumerate(contract.PLAN):
        raw=contract.source(c)
        nominal,off,_=contract.rep.plan(c)
        for mode in contract.rep.MODES:
            copy=contract.rep.encode(nominal,mode,off)
            v=verified(c,raw,copy)
            np.testing.assert_array_equal(v,nominal)
            groups.append(dict(case=i,mode=mode,ticks=len(raw),code_sha=sha256(raw.tobytes()).hexdigest(),
                               trace_sha=sha256(v.tobytes()).hexdigest(),copy_sha=sha256(copy.tobytes()).hexdigest()))
    tl.table(path,groups)
    print(len(groups),'representations',len(set(r['trace_sha']for r in groups)),'distinct commands')
if __name__=='__main__':
    certify(ROOT/sys.argv[1])
