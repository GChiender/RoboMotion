"""Scene injection scheduling. No hidden positions or obstacle geometry enter the guard."""
import json
from pathlib import Path
import numpy as np
from s2r_obstruction.clear import _distance,HALF_LENGTH,HALF_WIDTH
from s2r_hipphase.frame_delay import ROOT,require,read,dump,sha

HOME=ROOT/'unit_tests/task_p30w_s2r_wheelphase/vision'
GUARD=ROOT/'unit_tests/task_p30w_s2r_hipphase/guard'
PIN='bb0cf5f1ea53afbbb81920c5949e832c3ae2572ce0004e757c19ca17c4471a54'
KEYS=('blind','moving','occlusion','close')

def trigger(ctrl,sensors,box):
    """Select the FIRST eligible timestamp using current localization and prior sent action."""
    require(len(ctrl)>0 and np.all(np.diff(ctrl[:,0])==20)
            and np.array_equal(ctrl[:,0]+20,sensors[:,0]),'unaligned telemetry')
    sent=np.hypot(ctrl[:,2],ctrl[:,3])
    brisk=np.flatnonzero(sent>=.12)
    if not len(brisk):return -1,-1,-1.
    first=brisk[0]
    ms,x,y,yaw=sensors[:,:4].T
    l,b,r,t,_=box
    dx,dy=x-(l+r)/2,y-(t+b)/2
    c,s=np.cos(yaw),np.sin(yaw)
    hx,hy=(r-l)/2,(t-b)/2
    rx=abs(c)*HALF_LENGTH+abs(s)*HALF_WIDTH
    ry=abs(s)*HALF_LENGTH+abs(c)*HALF_WIDTH
    gap=_distance(dx,dy,hx,hy,c,s,np.maximum(abs(dx)-hx-rx,abs(dy)-hy-ry))
    # Each comparison is elementwise. No later pose or minimum over the future.
    close=np.flatnonzero((np.arange(len(ms))>=first)&(dx*c+dy*s<0)&(gap<=.25+1e-10))
    if not len(close):return int(ms[first]),-1,-1.
    k=close[0]
    return int(ms[first]),int(ms[k]),float(gap[k])

def packet(t):
    if t<0:return -1,-1
    cap=((t+19)//20)*20
    return cap,cap+20

def records():
    from s2r_hipphase.guard_audit import replay
    from s2r_hipphase.guard_play import overlay
    from s2r_hipphase.patrol import HERE,panel
    seal=GUARD/'SHA256SUMS'
    ref=GUARD/'正式/工单来源.csv'
    require(sha(seal)==PIN and sha(ref)+'  '+str(ref.relative_to(ROOT)) in seal.read_text().splitlines(),'prior')
    refs={r['site']:r for r in read(ref)}
    require(len(refs)==34,'panel')
    for row in panel():
        site,arm,mode,delay,(_,_,cfg),idx=row
        if arm!='normal':continue
        probe,origin,_=replay(row)
        require({k:str(v) for k,v in origin.items()}==refs.pop(site),'record changed')
        require(overlay(probe,'normal',None,None)['decision']=='go','unapproved')
        base=HERE/'巡检'/arm/f'{site}_{mode}'
        doc=json.loads((base/'log.json').read_text())
        start=probe.start+600
        end=doc['visits'][1]['ms']
        with np.load(base/'trace.npz',allow_pickle=False) as data:
            q=data['control']
            st=data['sensors']
        q=q[(q[:,0]>=start)&(q[:,0]<end)]
        st=st[(st[:,0]>start)&(st[:,0]<=end)]
        require(len(q)==(end-start)//20 and start==q[0,0] and end==st[-1,0],'leg')
        move,close,gap=trigger(q,st,cfg['detour']['extra'][0])
        yield probe,origin,q,st,move,close,gap
    require(not refs,'coverage')

def markers(probe,origin,move,close,gap):
    from s2r_hipphase.guard_depth import observe
    start=probe.start+600
    out=[]
    for case in KEYS:
        anchor=close if case=='close' else move
        onset=start-19 if case=='blind' else anchor+1 if anchor>=0 else -1
        cap,ready=packet(onset)
        reason='no_trigger'
        if cap>=0:
            pixels=probe.images['block'][((cap-start)//20)%3]
            if case=='occlusion':
                pixels=pixels.copy()
                pixels[probe.mask]=0
            reason,_=observe(probe.mask,pixels)
            require(reason in ('occupied','unknown'),'no stop')
        out.append(dict(site=origin['site'],case=case,commit_ms=start,
                        move_ms=move if case!='blind' else -1,onset_ms=onset,capture_ms=cap,
                        stop_ms=ready,reason=reason,trace_sha=origin['trace_sha'],
                        close_gap_m=gap if case=='close' else -1.))
    return out

if __name__=='__main__':
    rows=[]
    for probe,info,q,st,move,close,gap in records():
        rows.extend(markers(probe,info,move,close,gap))
    dump(HOME/'触发时刻.csv',rows)
    print(len(rows),sha(HOME/'触发时刻.csv'))
