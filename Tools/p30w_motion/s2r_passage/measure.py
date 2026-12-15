"""Post-run geometry. Reconstruct the 0.5 ms world and verify line of sight at each acquisition."""
from math import cos,sin,pi,remainder
import numpy as np
from s2r_watch import evaluate
from s2r_blind import audit as blind
from s2r_impact import spacing
from s2r_async.ground_score import yaw
from s2r_detour.score import clearance
from s2r_sentinel.audit import line
from s2r_vantage.timing_check import packets
from .study import require,occlude
classic=spacing.world
geometry=blind.geometry


def truth(c,age):
    if not c['speed']:return classic(c,age)
    delta=np.array(age)-c['start']
    duration=4000/c['speed']
    p=(delta>=0)&(delta<=duration)&c['target']
    return np.full(delta.shape,c['anchor'][0]+c['distance']),4+c['side']*(4*delta/duration-2),p


def shadow(boxes,points,px,py,present):
    """Independent batched segment/polygon crossings. Both boundaries block the target."""
    result=np.zeros_like(present)
    at=np.flatnonzero(present)
    if not at.size:return result
    x,y=points[at,0],points[at,1]
    dx=px[at]-x;dy=py[at]-y
    for l,b,r,t,_ in boxes:
        # Separating axes for an axis-aligned box and a segment.
        hits=(np.maximum(x,px[at])>=l)&(np.minimum(x,px[at])<=r)&(np.maximum(y,py[at])>=b)&(np.minimum(y,py[at])<=t)
        if hits.any():
            result[at]|=hits&(np.abs((l+r-2*x)*dy-(b+t-2*y)*dx)<=(r-l)*abs(dy)+(t-b)*abs(dx))
    return result


def region(boxes,c,q):
    p,inside,extent,shade,_,gap,fw,lat,x,y,h=geometry(c,q)
    hidden=shadow(boxes,q,x,y,p)
    return p,inside,extent,shade,hidden,gap,fw,lat,x,y,h


def additional(path,poses,s,c,z,body,log,ob,h,scan,arm,cells):
    result,rows=evaluate.measure(path,poses,s,c,z,body,log,ob,h,scan)
    n=result['horizon_ms']//20
    t=np.arange(n)*20
    x,y,present=truth(c,t-c['at'])
    q=body[:n]
    dx=x-q[:,0];dy=y-q[:,1];angle=yaw(q)
    a=np.round(dx*np.cos(angle)+dy*np.sin(angle),2)
    b=np.abs(np.round(dy*np.cos(angle)-dx*np.sin(angle),2))
    nominal=(a>=-.4)&(a<=1.90)&((b<=.84)|((a>=.64)&(b<=1.10)))
    ideal=present&(nominal|(c['wide']&(np.hypot(dx,dy)<=3.4)))
    shadowed=shadow(s['boxes'],q,x,y,present)
    intercept=ideal&~shadowed
    require(np.array_equal(scan[:n,2]==0,intercept),'measured range vs reconstructed world')
    require(not c['target'] or int(t[-1])+20>=c['start']+c['at']+(4000/c['speed'] if c['speed'] else 3980),'incomplete run')
    # The marked area is for planning only. Check every stored plant sample across the full route.
    min_dist=clearance(cells,body)
    stopped=bool(result['stopped']) if result['holds'] else True
    changed=[]
    for event in log['events']:
        if 'stale_credit' not in event:continue
        old,start=event['stale_credit']
        at=event['ms']
        require(old<start<=at and event['status']=='HOLD' and not event['permit'] and
            not event['current_clear'] and ob[at//20,8]==start,'mismatched reset')
        for onset,end,began in log['restarts']:
            if onset<=at<end:require(end-at>2000 and began>=start,'stale release')
        changed.append((at,old,start))
    starts=np.flatnonzero((scan[:n,2]==0)&present)
    came=np.flatnonzero(present)
    seq=np.flatnonzero(ob[:,17])
    onset=int(seq[0]*20) if seq.size else None
    require(onset==3000 and np.flatnonzero(z['requested'].any(axis=1))[0]*20==onset,'departure not aligned')
    route=sum(np.linalg.norm(np.diff(body[:,:2],axis=0),axis=1))
    target_at=c['at']+c['start']
    result.update(band_min_m=min_dist,met_band=int(min_dist>=.67),length_m=float(route),
                  expected_ms=target_at if c['target'] else None,reset_count=len(changed),
                  reset_at=changed[0][0] if changed else None,reset_old=changed[0][1] if changed else None,
                  reset_new=changed[0][2] if changed else None,stop_valid=int(stopped),
                  scene_at_ms=target_at if c['target'] else None,
                  raw_seen_ms=int(t[starts[0]]) if len(starts) else None,active_samples=len(came),
                  observed_count=int(intercept.sum()),intersect=int(result['gap_mm'] is not None and result['gap_mm']<=0))
    for i,row in enumerate(rows):
        row.update(x=float(q[i,0]),y=float(q[i,1]),heading=float(angle[i]),
            person_x=float(x[i]) if present[i] else None,person_y=float(y[i]) if present[i] else None,
            range_expected=int(intercept[i]),range_raw=int(not scan[i,2]),range_received=int(not ob[i,10]),
            early_alarm=int(ob[i,12]),rgb=int(ob[i,11]))
    for i,row in enumerate(rows):
        row.update(in_shadow=int(shadowed[i]),range_ideal=int(ideal[i]),additional=int(intercept[i] and not nominal[i]))
    result.update(in_shadow_ms=int(20*shadowed.sum()),masked_range=int((ideal&shadowed&(t%40==0)).sum()))
    return result,rows


def receipt(ticks,s,*args):
    # Check actual delayed/vetoed delivery separately from raw line of sight.
    t=np.arange(-120,20*len(ticks),20)
    clear=np.array([1]*6+[1-r['range_raw'] for r in ticks])
    require(np.array_equal(~packets(t,clear)[6:],[r['range_received'] for r in ticks]),'range queue')
    for v in ticks:
        if v['person_x'] is not None:
            pt=v['person_x'],v['person_y']
            require(v['in_shadow']==int(not line(s['boxes'],(v['x'],v['y']),pt)),'visibility')


def pixels(root,site,spec,c,ticks):
    walls=spec['boxes']
    poses=[(r['x'],r['y'],r['heading']) for r in ticks]
    with np.load(root/'mask/alert'/(site+'-rgb.npz')) as z:clock=z['clock'];rgb=z['rgb']
    X,Y,present=truth(c,clock[:,0]-clock[:,1]*4-c['at'])
    raw=full=part=seen=lost=removed=0
    for idx,(t,j,_,flag) in enumerate(clock):
        if not present[idx]:
            require(flag==0 and np.array_equal(rgb[idx],np.asarray(occlude.original((0,0,0),None,int(j),False))),'empty observation')
            continue
        i=t//20
        x,y,h=poses[i]
        if j:
            a,b,v=poses[i-1]
            x,y,h=a+.8*(x-a),b+.8*(y-b),v+.8*remainder(h-v,2*pi)
        point=X[idx],Y[idx]
        # Reconstruct the unmasked rectangle and clip using a separate line test.
        before=np.asarray(occlude.original((x,y,h),point,int(j),False))
        expected=before.copy()
        red=before[:,:,0]==214
        cols=np.flatnonzero(red.any(axis=0))
        sign=1-2*int(j)
        u,w=sign*cos(h),sign*sin(h)
        origin=x+.30*u,y+.30*w
        z=(point[0]-origin[0])*u+(point[1]-origin[1])*w
        for col in cols:
            d=(col+.5-48)*z/occlude.F
            target=origin[0]+z*u+d*w,origin[1]+z*w-d*u
            if not line(walls,origin,target):
                expected[:27,col,:]=[116,128,143]
                expected[27:,col,:]=[80,92,96]
        require(np.array_equal(expected,rgb[idx]),'camera exposure '+str((site,t,j)))
        first=int(red.sum());second=int((expected[:,:,0]==214).sum())
        require(first>=second and flag==int(second>=9),'marker')
        full+=int(first>0 and second==0)
        part+=int(0<second<first)
        removed+=first-second
        lost+=int(first>=9 and second<9)
        seen+=int(flag==1)
        raw+=int(first>=9)
    return dict(visible_frames=seen,clear_view_frames=raw,full_frames=full,partial_frames=part,
        lost_frames=lost,removed_pixels=removed,optical_consistency=1)
