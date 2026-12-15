"""Local timing definitions. The oldest view sets the pair deadline."""
from pathlib import Path
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_pairpath/main'
BASE='dead7ec13cfb994f18f0ad113c33692c1ffab38ab9f81fa61243211cb1d282d0'
MS=1_000_000
ARMS=('A1','B1','B2','A2')
def intervals(times):
    d=[b-a for a,b in zip(times,times[1:])]
    if len(times)<2 or min(d)<0:raise ValueError('noncausal')
    return d

def slots(j):
    if type(j)!=int or j not in (0,1):raise ValueError('invalid lens')
    return j,j+2

def delivery(t):
    return ((t+20*MS-1)//(20*MS))*(20*MS)
