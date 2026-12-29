"""Secondary screening of candidate mechanisms on earlier development exposures only."""
from itertools import product
from terminal import table
from combined import run_mix
from measure import ROOT,sim
from waypoints import waypoints
import sys
if __name__=='__main__':
    labels=['lift-double-normal','lift2-double-normal','all-double-normal']
    keys=list(sim.matrix('short'))+list(sim.matrix('check'))+list(waypoints())[::9]+list(sim.matrix('phase'))[1::11]
    table(ROOT/sys.argv[1],labels,keys,run_mix)
