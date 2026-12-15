from dataclasses import dataclass
import numpy as np
from .guard_gate import Frame,commit
from s2r_rebound.clock import Slot

@dataclass(frozen=True)
class Probe:
    scope:str
    job:str
    start:int
    received:list
    handoff:dict
    mask:np.ndarray
    images:dict

# The following emitter is part of the mock environment. Its private script
# is never passed to commit(). Only arrived range data and map reports are.
def _emit(p,case,change):
    due=p.start+600
    packets=[]
    sources=[]
    for i,ms in enumerate((540,560,580)):
        active=change is not None and change<=ms
        source='block' if active else 'free'
        if case=='joint_miss':source='free'
        if case=='false_alarm':source='block'
        if active and case in ('narrow','low'):source=case
        image=p.images[source][i]
        if case=='occlusion' and i==2:
            image=image.copy()
            image[p.mask]=0
        received=p.start+ms+20+int(case=='late_frame' and i==2)
        if received>due or (case in ('loss','missing_block') and i==1):continue
        frame=Frame('old' if case=='other_job' else p.scope,
                    p.start+ms-20*int(case=='replay' and i==2),received,image)
        packets.append(frame)
        sources.append(source+str(i))
    return packets,','.join(sources)

def _primary(p,arrived):
    def snap(t):
        visible=any(x<=t for x in arrived)
        return t,int(visible),visible
    s=Slot(p.job,p.start)
    for args in p.received:s.frame(*args)
    s.prepare(p.start+400,*snap(p.start+350))
    end=p.start+600
    answer=s.commit((p.job,p.start),p.start+450,end,*snap(end))
    return answer['decision'],s,snap(end)

def overlay(probe,case,change,report):
    messages,source=_emit(probe,case,change)
    arrived=[] if report is None or report>600 else [probe.start+report]
    primary,slot,snapshot=_primary(probe,arrived)
    out=commit(primary,probe.scope,probe.start+600,probe.mask,messages)
    matched=slot.follow(probe.start+600,*snapshot,probe.handoff)
    # Score against intervention script only after both decisions have been recorded.
    blocked=change is not None and change<=600
    return dict(case=case,change_ms=change,report_ms=report,primary=primary,
                map_visible=int(bool(arrived)),matched=int(matched),packets=len(messages),
                sources=source,**out,unsafe_primary=int(primary=='go' and blocked),
                false_go=int(out['decision']=='go' and blocked),
                extra_hold=int(not blocked and primary=='go' and out['decision']=='hold'))
