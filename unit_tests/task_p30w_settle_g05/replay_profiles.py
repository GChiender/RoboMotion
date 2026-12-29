"""Bounded stopping, backward reachable velocity. No held-out data."""
import sys
import numpy as np
from measure import ROOT,angle
from constraint import Cap,Envelope,compare
from end_plan import Stop
from suite import keys

def compare_one(args):
    name,k=args
    Stop.rule,Stop.stop=name.split('-')
    Cap.form='interval'
    try:return dict(law=name,**angle(k,Cap,Stop))
    except (ValueError,AssertionError,KeyError) as e:print(name,k,repr(e),flush=True);return None
if __name__=='__main__':
    compare(ROOT/sys.argv[1],[sys.argv[2]],[k for g in sys.argv[3:]for k in keys(g)],compare_one,14)
