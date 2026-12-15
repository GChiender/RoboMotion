"""Only replace the recognition clock. No authority to start a real device."""
from pathlib import Path
import sys
from unittest.mock import patch
from contextlib import contextmanager
from s2r_rate import capture
from s2r_unified import run
from . import clock,delay
from s2r_split import rear
from s2r_lighting.scene import Room
from contextlib import nullcontext
from .clock import HERE,PIN,PLAN,PREVIOUS,require,sha,delivered,MS,WARM,CALL,TTL

old_reject=capture.rejected
def rejected(meta):
    if meta['fault']=='image_deadline':
        return old_reject(dict(meta,fault='camera_stuck'))
    return old_reject(meta)

def expiration(table):
    previous=WARM
    last=-CALL
    onset=None
    for i,(seq,f,r,q,when,err) in enumerate(table):
        if not (seq==i+7 and f<r<q<when and err>=0 and when>=last+CALL):
            raise ValueError('unexpected delivery sequence')
        tick=delivered(int(when))
        # The last control cycle before arrival must be able to use the prior view.
        if onset is None and tick-previous>TTL:
            onset=int((previous+TTL)//CALL*20)
        last=when
        previous=f-err
    return onset

def schedule(arm):
    data={}
    for a in clock.trace(arm):
        t=delivered(a['rear_ns'])//MS
        require(t not in data and t*MS-40*MS<=a['front_ns']<a['rear_ns']<=t*MS<a['dq_ns']<a['commit_ns'],'cadence')
        data[t]=tuple(a[key] for key in ('seq','front_ns','rear_ns','dq_ns','commit_ns','margin_ns'))
    return data

@contextmanager
def register(s,k,arm,independent=False):
    TABLE=sha(clock.path(arm))
    require(arm in ('edge','over','fresh') and sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(HERE/'plan.md')==PLAN,'invalid plan')
    scale=clock.resolution(arm)
    require(sha(Path(rear.__file__))=='31faae5731a123847564acdf6e876f110e7eb7598020c2537c7becac64b36e8e','sampling changed')
    camera=patch.object(Room,'frame',rear.reference2 if independent else rear.mean2) if scale==2 else nullcontext()
    with capture.register(s,k),camera:
        origin=run.registration
        def pin():
            rec=origin()
            rec['rate'].update(concurrency='gpu_features_serial',delay_source=sha(Path(delay.__file__)),overhead_ms=0,treatment=arm,timing=TABLE,render_scale=scale,area_source=sha(Path(rear.__file__)),
                field=sha(HERE/'field.md'),rate_plan=PLAN,source=sha(Path(__file__)),model_clock=sha(Path(clock.__file__)),predecessor=PIN)
            return rec
        def timeline(name):
            require(name=='rx20','timing')
            return schedule(arm)
        with patch.object(run,'registration',pin),patch.object(run.window,'timeline',timeline),patch.object(capture,'rejected',rejected):
            yield

if __name__=='__main__':
    root,s,k,arm=sys.argv[1:]
    with register(s,k,arm):capture.execute(Path(root),s,k)
