"""Follow the simulated short target beyond the side strip until it leaves the scene."""
import sys
from pathlib import Path
from unittest.mock import patch
from . import live,livegrade,slope,low,shorttarget,low_follow
from .experiment import HERE,sha

class Policy:
    def __init__(self,ref,view,grade,key):
        self.det=low_follow.Follow(ref,view,grade)
    def sample(self,t,img):
        return self.det.sample(t,img)['follow20']

def specs():
    return [[s,k,v,'follow20'] for s,k in [('U801','right'),('U826','left'),('U801','clear')] for v in (0,50)]
def pins():
    return {**shorttarget.pins(),**{f.name:sha(f) for f in [HERE/'跟踪计划.md',Path(__file__),Path(low_follow.__file__),Path(shorttarget.__file__)]}}

if __name__=='__main__':
    with patch.object(shorttarget,'Policy',Policy),patch.multiple(live,Film=shorttarget.Film,specs=specs,pins=pins):
        if sys.argv[1]=='run':live.launch(Path(sys.argv[2]),int(sys.argv[3]))
        elif sys.argv[1]=='check':livegrade.score(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
        else:raise ValueError('mode')
