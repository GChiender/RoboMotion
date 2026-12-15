from pathlib import Path
from unittest.mock import patch
import sys
from . import bounded,run,relay,proposals

def simulate(dest,site,arm):
    old=relay.Round.again
    original=run.run.registration
    def again(self,a,scene,cam):
        next_graph=old(self,a,scene,cam)
        proposals.bind(next_graph)
        return next_graph
    def register():
        return dict(**original(),revisit={k:run.sha(Path(__file__).with_name(k+'.py')) for k in ('proposals','campaign')})
    with patch.object(relay.Round,'again',again),patch.object(run.run,'registration',register):
        if arm=='normal':bounded.run(dest,site)
        else:run.execute(dest,site,arm)
if __name__=='__main__':simulate(Path(sys.argv[1]),*sys.argv[2:])
