from pathlib import Path
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_camloop/main'
from functools import lru_cache
from hashlib import sha256
import json
MS=1_000_000
PROFILES=('native','edge20','edge10')
BASE='3705112c7de6f7a57467a1987bca371e451f7241515fe4cc1e7b911446bd0637'

def tick(ns):
    return ((ns+20*MS-1)//(20*MS))*20

def times(raw,zero,profile,age):
    f,r,d,e=raw
    due=max(d,e)
    if not (f<r<=e and f<=d and profile in PROFILES):raise ValueError('bad pair')
    ready=f+age if profile=='native' else due+int(profile[4:])*MS
    if ready<due:raise ValueError('before dequeue')
    return tuple(x-zero for x in (f,r,due,ready))

@lru_cache(None)
def source():
    from s2r_rgb.inputs import LIVE_RECORD
    from s2r_crossdepth.clockfit import CHECK
    def camera(name):
        for i in range(1,10):
            with (LIVE_RECORD/'同步影像'/name/f'{i:07d}.jsonl').open() as f:
                for line in f:yield json.loads(line)
    rows=[];h=sha256()
    for i,(a,b) in enumerate(zip(camera('video2'),camera('video0'),strict=True)):
        if a['sequence']!=i or b['sequence']!=i or a['boot_id']!=b['boot_id']:raise ValueError('bad link')
        f,r,d,e=row=(a['v4l2_mono_ns'],b['v4l2_mono_ns'],a['board_dequeue_mono_ns'],b['board_dequeue_mono_ns'])
        h.update(f'{i},{f},{r},{d},{e}\n'.encode())
        rows.append(row)
    if len(rows)!=5301 or h.hexdigest()!=CHECK:raise ValueError('D timing version')
    return tuple(rows)

def timeline(profile):
    from s2r_recovery.simulate import CAM,route
    rows=source()
    historic=route.original(CAM)
    result={}
    for i in range(7,len(rows)):
        f,r,dq,avail=times(rows[i],rows[7][1],profile,historic[i]['age_ns'])
        t=tick(r)
        if t in result or not (t*MS-40*MS<=f<r<=t*MS<dq<=avail):raise ValueError('noncausal')
        result[t]=(i,f,r,dq,avail,historic[i]['conversion_ns'])
    return result

def clock_gate(schedule):
    """Offline exact clock monitor. Retain the lease and range safeguards."""
    from s2r_watch.order import OrderedGate
    from s2r_watch.stage import Gate
    by_serial={i-1:(f-margin,end) for i,f,_,_,end,margin in schedule.values()}
    class Exact(OrderedGate):
        def sample(self,t,**data):
            if self.phase=='review':return False
            old=self.image
            first=self.release
            decision=Gate.sample(self,t,**data)
            if self.phase=='review':return False
            stamp=t-data['age_ms']
            seq=data['serial']
            prior=self.stamp
            correct=seq==5 and abs(stamp+104.002188)<1e-6
            if seq in by_serial:
                expected,end=by_serial[seq]
                correct=abs(stamp-expected/MS)<1e-6 and end<=t*MS
            if not correct or prior is not None and (
                    data['range_ms']<self.depth or seq-old not in (0,1)
                    or (seq==old and abs(stamp-prior)>1e-6)
                    or (seq!=old and stamp<=prior)):
                self.phase='review'
                self.release=first
                return False
            self.stamp=stamp
            self.depth=data['range_ms']
            return decision
    return Exact
