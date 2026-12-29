"""Replay an explicit frozen choice. No controller selection inside a rollout."""
from time_band import ROOT,run,trial,Plan
from fused import Combined
import sys
def one(key):
    g,k=key
    return dict(group=g,**trial(k,Combined,Plan))
if __name__=='__main__':
    Combined.formula=sys.argv[3]
    run(ROOT/sys.argv[1],sys.argv[4:],int(sys.argv[2]),one)
