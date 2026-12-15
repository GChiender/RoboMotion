"""D schedule without gaps, only synthetic pixels stop changing for two seconds."""
from contextlib import contextmanager
from unittest.mock import patch
from s2r_camloop import run
from s2r_camloop.timing import timeline

@contextmanager
def frozen():
    clock=timeline('edge10')
    timings=list(clock)
    from s2r_lighting import scene
    base=scene.Room
    class TestRoom(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.last={}
            self.count=[0,0]
        def frame(self,q,cam,point=None):
            at=timings[self.count[cam]]
            self.count[cam]+=1
            source=super().frame(q,cam,point)
            if 7900<=at<9900:return self.last[cam].copy()
            self.last[cam]=source.copy()
            return source
    with patch.object(run,'timeline',lambda _:clock),patch.object(scene,'Room',TestRoom):
        yield
