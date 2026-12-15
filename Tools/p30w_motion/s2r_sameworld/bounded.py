"""Keep sampling the real simulated stop after the final pair. Never create extra vision inputs."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
from . import run as entry
from .run import require,sha,HERE

def run(dest,s):
    base=entry.run.base
    clocks=base.clocks
    prior=entry.instrument
    def transform(code,arm):
        text=prior(code,arm)
        key='    sid=scene'
        require(text.count(key)==1,'wrong upstream loop')
        return text.replace(key,"    require(limit==900000,'mission bound')\n    limit=909000\n"+key)
    @contextmanager
    def limited(profile):
        final=max(base.timeline(profile))
        require(900000<=final<900140,'capture boundary')
        with clocks(profile):
            camera=base.route.Camera
            prior_push=camera.push
            def observable(bus,serial,cam,stamp,ready,flag):
                if stamp+cam*4-80>final:return
                return prior_push(bus,serial,cam,stamp,ready,flag)
            with patch.object(camera,'push',observable):yield
    original=entry.run.registration
    def reg():return dict(**original(),cutoff=sha(Path(__file__)),coverage=sha(HERE/'limits.md'))
    with patch.object(base,'clocks',limited),patch.object(entry,'instrument',transform),patch.object(entry.run,'registration',reg):
        entry.execute(dest,s,'normal')
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
