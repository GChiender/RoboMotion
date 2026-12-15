"""Offline audits for extended crossing. The observer never imports these labels."""
import numpy as np
from s2r_sweep.envelope import static_clearance
from s2r_clearview.camera_scene import HERE,sha,need
from s2r_clearview.camera_score import intervals,timing
from s2r_clearview.low_run import overlap

MODES=('wide8','crop5','crop3.625','crop1.5')
CLOCK=tuple(range(30,20030,50))
SITES=('U801','U812','U825','U826')


def clearance(scene,center,axis,side,start):
    """Exact segment of the target center, including the return and both endpoints."""
    need(side in (-1,1) and start in (3.,1.75),'path')
    poses=np.zeros((2,7))
    poses[:,3]=1.
    poses[:,:3]=center+np.array([-start,.72])[:,None]*side*axis
    return static_clearance(poses,scene,radius=.14)


def path_plan(scene,center,axis,c):
    if not c['target']:return (('empty',None,None),)
    short=clearance(scene,center,axis,c['side'],1.75)
    far=clearance(scene,center,axis,c['side'],3.)
    need(short['clear'],'legacy path unsafe')
    if not far['clear']:return (('wall',short['margin_m'],far['margin_m']),)
    return (('old',short['margin_m'],far['margin_m']),('extended',far['margin_m'],far['margin_m']))


def earliest(pose,c,extended):
    """Rebuild the moving zone using independently reconstructed half-ms target positions."""
    if not c['target']:return None
    rel=np.arange(len(pose))*.5-c['reference']
    start=-3648 if extended else -1648
    need(rel[0]<=start and rel[-1]>=3980 and c['distance']==1.4,'coverage')
    keep=((rel>=start)&(rel<1440))|((rel>=2540)&(rel<3980))
    t=rel[keep]
    lat=c['side']*np.where(t<0,-.72+.000625*t,np.where(t<1440,-.72+.001*t,3.26-.001*t))
    x,y,h=c['anchor']
    q=pose[keep]
    dx=x+1.4*np.cos(h)-lat*np.sin(h)-q[:,0]
    dy=y+1.4*np.sin(h)+lat*np.cos(h)-q[:,1]
    w,i,j,k=q[:,3:7].T
    theta=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
    f=np.round(dx*np.cos(theta)+dy*np.sin(theta),2)
    l=np.round(dy*np.cos(theta)-dx*np.sin(theta),2)
    inside=(f>=-.4)&(f<=1.9)&(np.abs(l)<=.84)
    ids=np.flatnonzero(inside)
    return float(t[ids[0]]+c['reference']) if len(ids) else None


def pose_truth(row,c,plant):
    parent=next(a for a in (HERE/row['source']).parents if a.name=='lookout')
    file=parent/(row['site']+'-body.npz')
    need(file.resolve()==file and sha(file)==row['pose'],'pose digest')
    with np.load(file) as z:q=z['q']
    need(q.shape==(28001,7) and np.isfinite(q).all(),'truth shape')
    np.testing.assert_array_equal(q[40::40],plant[:len(q)//40,:7])
    old=float(row['entry_ms']) if row['entry_ms'] else None
    need(earliest(q,c,False)==old,'legacy entry')
    return q


def evaluate(r,c,path,deg,h,pose,frames,meta):
    route,margin,check=path
    live=c['target']
    early=route=='extended'
    ref=c['reference']
    onset=ref-(3648 if early else 1648)
    entry=earliest(pose,c,early)
    stop=min(ref,entry) if entry is not None else ref
    need(tuple(f[0] for f in frames)==CLOCK,'exposure phase')
    need(all((f[2]==bool(live and (onset<=f[0]<=ref+1440 or ref+2540<=f[0]<=ref+3980)))
             for f in frames),'target time')
    out=[];events=[]
    for i,mode in enumerate(MODES):
        seq=intervals(frames,i-len(MODES))
        vis=[f[3][i] for f in frames]
        first=next((f[0] for f in frames if f[3][i] and f[0]<ref+1440),None)
        key=dict(site=r['site'],kind=r['kind'],deg=deg,route=route,
                 target=('short' if h==.55 else 'tall') if live else 'empty',detector=mode)
        v=dict(**key,**meta,frames=len(frames),segments=len(seq),start_m=(3. if early else 1.75) if live else None,
               margin_m=margin,candidate3_margin_m=check,first_visible_ms=first,
               present=sum(f[2] for f in frames),hidden=sum(f[2] and not f[3][i] for f in frames),
               exposed_px=sum(vis),first_alarm_ms=next((z['begin_ms'] for z in seq if z['state']=='alarm'),None),
               n_unknown=sum(z['frames'] for z in seq if z['state']=='uncertain'),
               n_alarm=sum(z['frames'] for z in seq if z['state']=='alarm'),
               false_events=sum(z['state']=='alarm' for z in seq) if not live else None,
               off_frames=sum(int(f[i-len(MODES)]['warning']) for f in frames if not f[2]),
               onset_ms=onset if live else None,reference_ms=ref if live else None,
               old_entry_ms=float(r['entry_ms']) if live else None,entry_ms=entry,
               deadline_ms=stop if live else None)
        for tag,start,finish,edge in [('',onset,ref+1440,stop),('reverse_',ref+2540,ref+3980,ref+2540)]:
            info=timing(seq,start,finish,edge)
            v.update({tag+k:value if live else None for k,value in info.items()})
            gap=finish-edge+500-overlap(seq,edge-500,finish) if live else None
            v[tag+'uncovered_ms']=gap
            v[tag+'continuous']=int(gap==0) if live else None
        warn=v['warning_ms']
        v['first_to_end_gap_ms']=ref+1440-warn-overlap(seq,warn,ref+1440) if warn is not None else None
        v['alarm_delay_ms']=warn-onset if warn is not None else None
        for branch in ('inner','outer'):
            v[branch+'_ms']=next((f[1] for f in frames if f[-len(MODES)][branch] and onset<=f[0] and f[1]<ref+1440),
                                None) if live and mode=='wide8' else None
        out.append(v)
        events.extend(dict(**key,piece=j+1,**z) for j,z in enumerate(seq))
    for v in out:
        v['wide_gain_ms']=v['warning_ms']-out[0]['warning_ms'] if (
            out[0]['warning_ms'] is not None and v['warning_ms'] is not None) else None
    return out,events
