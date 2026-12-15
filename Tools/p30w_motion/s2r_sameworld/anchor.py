"""Start an independent heading watch on the last verified home tick in the same world."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import campaign as c
from s2r_clearview.veto import Observe

def anchor(watch,t):
    if (type(t) is not int or t<=0 or t%200 or not isinstance(watch,Observe)
          or vars(watch)!=vars(Observe())):raise ValueError('not a fresh watch at a home tick')
    watch.previous=t

def simulate(dest,site,arm):
    original=c.relay.Round.again
    register=c.run.run.registration
    def again(self,graph,scene,cam):
        if not self.cut or self.last!=self.cut or graph.last!=self.cut or graph.pre.previous!=self.cut:
            raise ValueError('missing predecessor')
        result=original(self,graph,scene,cam)
        anchor(result.pre,self.cut)
        return result
    def registration():return dict(**register(),anchor=c.run.sha(Path(__file__)))
    with patch.object(c.relay.Round,'again',again),patch.object(c.run.run,'registration',registration):
        c.simulate(dest,site,arm)
if __name__=='__main__':simulate(Path(sys.argv[1]),*sys.argv[2:])
