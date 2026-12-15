"""Matched pair test with a shared exposure and different vetoes."""
from pathlib import Path
import sys,hashlib
from unittest.mock import patch
from . import run,sensor
from .run import vision,require,HERE,sha,feed

class SameFrame(run.Images):
    def capture(self,t,q):
        if t<-120:return
        if t<feed.pose_clock(self.stamp):return
        k=self.stamp
        require(t==feed.pose_clock(k),'incomplete capture')
        x=vision.position(self.c['side'],k-self.c['reference'],self.extended) if self.c['target'] else None
        depth=self.r.frame(self.deg,q,x)
        clip=sensor.clip(depth,self.r.reference)
        vote=self.r.sample(k,depth)
        base=self.near.sample(k,clip)['follow20']
        digest=hashlib.sha256(depth.tobytes()+clip.tobytes()).hexdigest()
        self.photos.append((q.copy(),digest))
        self.frames.append([self.s,k,k+80,bool(base['warning']),base['quality'],
            bool(vote['warning']),vote['quality'],bool(vote['outer']),bool(vote['inner'])])
        self.stamp+=50

def sources():
    return {p.name:sha(p) for p in (Path(__file__),Path(sensor.__file__),HERE/'成像计划.md')}
def design(stage):
    require(stage in ('matched','truncated'),'stage')
    return dict(run.generate(stage),formal=sources())
def invoke(root,n,spec):
    with patch.object(run,'Images',SameFrame):
        run.launch(root,n,spec)
    require(spec['formal']==sources(),'changed source')
if __name__=='__main__':invoke(Path(sys.argv[1]),int(sys.argv[2]),design(sys.argv[3]))
