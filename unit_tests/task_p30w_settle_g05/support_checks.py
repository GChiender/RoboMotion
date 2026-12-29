"""Evaluate constrained support in isolation from the angle and PPO protocols."""
import sys
from wheel_margin import plans
from right_memory import Memory
from bilateral import grid
from measure import ROOT

class Interim(Memory):
    memory_test='lateral'
    axes=('roll',)
    window='full'

if __name__=='__main__':
    grid.RawTurn=Interim
    grid.inputs=plans
    grid.run(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]))
