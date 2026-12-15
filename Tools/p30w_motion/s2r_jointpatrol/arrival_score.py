"""Frozen first-goal audit. Never runs a simulated or real controller on a device."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys
import math
import numpy as np

from s2r_jointloop import land
from s2r_crossing.grade import read
from s2r_crossing.experiment import load,write,sha,require
from s2r_traction.hold_run import gc,instant
from s2r_sweep.study import capped
from s2r_sweep.clock_review import table
from .arrival import local,terminal,arrival_frame,cause,project,shadow,section

ROOT=Path(__file__).resolve().parents[3]
HIST=ROOT/'unit_tests/task_p30w_s2r_earlystop'
PIN='9799bcb05f5311498e399cb44fcbf66f45e9fcbd32475d0a72fcd5fa1d9d28ed'
SIZES={'原段':24,'短段':24,'新图':36,'净空':20}


def tasks():
    seal=HIST/'SHA256SUMS'
    require(sha(seal)==PIN,'source manifest')
    manifest={path:d for d,path in (line.split('  ',1) for line in seal.read_text().splitlines())}
    jobs=[]
    for name,count in SIZES.items():
        scores=HIST/'main/核验'/(name+'.csv')
        design=HIST/'main'/name/'设计.json'
        for p in (scores,design):require(sha(p)==manifest[str(p.relative_to(ROOT))],'score or design')
        entries=read(scores)
        plan=load(design)
        require(plan['device'] is False and len(entries)==len(plan['jobs'])==count,'roster')
        require({(r['batch'],r['site'],r['kind']) for r in entries}=={tuple(j[:3]) for j in plan['jobs']},'coverage')
        for r in entries:
            world=plan['cases'][r['batch']]['cfg']['maps'][r['site']]
            jobs.append((name,r,world))
    return jobs


def load_case(row):
    p=HIST/'main'/row['source']
    log=p.with_name('review.json')
    require(sha(p)==row['trace'] and sha(log)==row['log'],'trace or log')
    doc=load(log)
    require(doc['layout']==row['site'] and doc['reason']==row['reason'],'receipt')
    _,xy,h,inspect=doc['tasks'][0]
    require(not inspect,'not a moving first task')
    return p,doc,[*xy,h]


def time_series(p):
    with np.load(p,allow_pickle=False) as z:
        ob=z['observations'];req=z['requested'];cmd=z['command'];depth=z['ranges']
        state=np.vstack((z['warm'][-1,:7],z['plant'][:,:7]))
        columns=z['columns']
    n=len(cmd)
    require(tuple(columns[:5])==('ms','step','x','y','heading') and columns[17]=='permitted' and
            ob.shape==(n,20) and len(state)==n+1 and req.shape==cmd.shape==(n,3)
            and np.array_equal(ob[:,0],20*np.arange(n)) and np.isfinite(ob).all()
            and np.isfinite(state).all() and not req[ob[:,17]==0].any(),'timing')
    prev=np.vstack((np.zeros((1,3)),cmd[:-1]))
    np.testing.assert_allclose(cmd,prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),rtol=0,atol=1e-12)
    w,x,y,z=state[:,3:7].T
    heading=np.arctan2(2*(w*z+x*y),1.-2*(z*z+y*y))
    truth=np.column_stack((state[:,:2],heading))
    return ob,req,cmd,depth,truth


def recheck(scene,doc,i,goal,ob,depth):
    event=doc['geometry'][i]
    t=event['ms']; k=t//20; j=k-5
    require(t%20==0 and 0<=j<k<len(ob) and len(depth)==len(doc['geometry']) and
            np.allclose(event['prior'],ob[j,2:5],atol=1e-12,rtol=0) and event['goal']==goal,'frame clock')
    frame=dict(stamp_ms=t-100,depth_mm=depth[i],calibration=land.CALIBRATION)
    fit=land.GeometryGate(scene).check(t,frame,event['prior'],goal)
    require(fit==event['result'] and fit['age_ms']==100 and not fit['conflict'],'geometry replay')
    verdict=cause(fit['error_m'],fit['position_pad_m'],fit['error_deg'],fit['yaw_pad_deg'])
    replies=[r for r in doc['replies'] if r['index']==0 and r['ms']==t]
    accepted=int(bool(replies and replies[0]['accepted']))
    require((verdict=='ok')==fit['allow'] and len(replies)==int(fit['allow']) and
            (not replies or accepted or doc['reason']=='action_timeout'),'first-task receipt')
    return j,k,fit,verdict,accepted


def controls(ob,req,goal,start,a,b):
    """Rebuild the last active leg in order, including the speed limit outside center()."""
    modified=[]
    for i in range(a,b+1):
        x,y,h=ob[i,2:5]
        q=instant(x,y,round(h,5))
        raw=gc.approach(q,goal[:2],goal[2],bool(ob[i,17]))
        u=gc.variant.adjust('center',q,goal[:2],goal[2],start,raw)
        old=capped('slow',q,start,u)
        if not np.allclose(old,req[i],atol=1e-11,rtol=0):raise ValueError('request reconstruction')
        alt=shadow([x,y,h],goal,start,u)
        v=capped('slow',q,start,alt)
        if np.max(abs(np.subtract(old,v)))>1e-11:
            require(ob[i,17] and old[0]>0 and v[0]>0 and old[2]==v[2] and
                    math.hypot(*v[:2])<=.100000001,'edit outside admissible motion')
            modified.append((i,v))
    return modified


def metrics(name,row,scene):
    p,doc,goal=load_case(row)
    start=scene['start']
    item=dict(group=name,batch=row['batch'],site=row['site'],kind=row['kind'],reason=row['reason'],
       route_passed=int(row['passed']),goal_x=goal[0],goal_y=goal[1],goal_rad=goal[2],
       length_m=math.dist(goal[:2],start),trace=row['trace'],log=row['log'],source=row['source'])
    i=arrival_frame(doc['geometry'],goal)
    if i is None:
        require(row['reason'] in ('action_timeout','hold_timeout') and row['signed']=='0','missing goal')
        return dict(item,observed=0),[],[]
    ob,req,cmd,depth,truth=time_series(p)
    j,k,fit,verdict,accepted=recheck(scene,doc,i,goal,ob,depth)
    a,b,z=terminal(req,cmd,j)
    require(not ob[a:k,1].any() and not cmd[z:k].any() and not req[b:k].any(),'first zero')
    est=ob[:,2:5]
    alt=controls(ob,req,goal,start,a,b)
    e=np.array([local(v,goal) for v in est[a:k+1]])
    mid=a+int(np.flatnonzero(e[:,0]<180)[0])
    end=a+int(np.flatnonzero(e[:,0]<=60)[0])
    require(a<=mid<end<=b<=z<=j<k and not req[end:b,1].any(),'attenuation')
    geo=[*fit['xy_m'],fit['yaw_rad']]
    error=fit['error_m']*1000
    pad=fit['position_pad_m']*1000
    snap=truth[j]
    before=truth[z]
    item.update(observed=1,verdict=verdict,allow=int(fit['allow']),accepted=accepted,depth_index=i,frame_ms=j*20,decision_ms=k*20,
        true_mm=math.dist(snap[:2],goal[:2])*1000,est_mm=math.dist(est[j,:2],goal[:2])*1000,
        geo_mm=error,pad_mm=pad,bound_mm=error+pad,margin_mm=80-error-pad,
        geo_deg=fit['error_deg'],pad_deg=fit['yaw_pad_deg'],bound_deg=fit['error_deg']+fit['yaw_pad_deg'],
        true_deg=local(snap,goal)[2],est_deg=local(est[j],goal)[2],
        prior_error_mm=math.dist(est[j,:2],snap[:2])*1000,fit_error_mm=math.dist(geo[:2],snap[:2])*1000,
        fit_yaw_error_deg=abs(local(geo,snap)[2]),geo_along_mm=local(geo,goal)[0],geo_side_mm=local(geo,goal)[1],
        inliers=fit['inliers'],residual_mm=fit['residual_mm'],decision_true_mm=math.dist(truth[k,:2],goal[:2])*1000,
        approach_ms=a*20,req_zero_ms=b*20,cmd_zero_ms=z*20,
        req_zero_along_mm=local(est[b],goal)[0],req_zero_side_mm=local(est[b],goal)[1],
        zero_side_mm=local(before,goal)[1],frame_side_mm=local(snap,goal)[1],
        abs_side_growth_mm=abs(local(snap,goal)[1])-abs(local(before,goal)[1]),
        first_edit_ms=alt[0][0]*20 if alt else None,last_edit_ms=alt[-1][0]*20 if alt else None,
        edits=len(alt),active_ticks=b-a,peak_delta_vy=max((abs(v[1]-req[t,1]) for t,v in alt),default=0.))
    phases=[('incoming',a),('within180',mid),('within60',end),('request_zero',b),('command_zero',z),
            ('capture',j),('decision',k)]
    points=[];edges=[]
    for n,(phase,t) in enumerate(phases):
        obs=local(est[t],goal);real=local(truth[t],goal)
        tag=dict(group=name,batch=row['batch'],site=row['site'],phase=phase,ms=t*20)
        points.append(dict(tag,true_along_mm=real[0],true_side_mm=real[1],true_deg=real[2],
            est_along_mm=obs[0],est_side_mm=obs[1],est_deg=obs[2],
            req_vx=req[t,0],req_vy=req[t,1],req_yaw=req[t,2],cmd_vx=cmd[t,0],cmd_vy=cmd[t,1],cmd_yaw=cmd[t,2]))
        if not n:continue
        start_name,l=phases[n-1]
        side=local(truth[l],goal)[1]
        edges.append(dict(tag,from_phase=start_name,start_ms=l*20,duration_ms=(t-l)*20,
            true_move_mm=side-real[1],requested_projection_mm=project(req[l:t],est[l:t,2],goal[2]),
            command_projection_mm=project(cmd[l:t],est[l:t,2],goal[2]),abs_growth_mm=abs(real[1])-abs(side)))
    return item,points,edges


def single(job):
    try:return metrics(*job)
    except Exception as ex:
        name,r,_=job
        raise ValueError((name,r['site'],r['batch'],str(ex)[:170])) from ex


def compare_v904(rows):
    """The two goals are collinear but not identical. Compare the same world-space sections."""
    output=[]
    for s in rows:
        if s['group']!='短段' or s['site']!='V904':continue
        old,=[r for r in rows if r['site']=='V904' and r['group']=='原段' and r['batch']==s['batch']]
        p,h,short=load_case(s)
        ref,r,long=load_case(old)
        require(s['kind']==old['kind'] and np.allclose(h['tasks'][1][1],r['tasks'][1][1]) and
                abs(local(short,long)[1])<1e-6 and abs(local(short,long)[2])<1e-6,'different bearing')
        with np.load(p) as x,np.load(ref) as y:
            n=min(s['req_zero_ms'],old['req_zero_ms'])//20
            first=int(np.flatnonzero(np.max(abs(x['requested'][:n]-y['requested'][:n]),axis=1)>1e-10)[0])
            for key in ('observations','requested','command','plant','mit','torques'):
                t=first+int(key=='observations')
                np.testing.assert_allclose(x[key][:t],y[key][:t],atol=1e-10,rtol=0)
            u,v=x['requested'][first],y['requested'][first]
            require(max(abs(u[:2]-v[:2]))<1e-10 and abs(u[2]-v[2])>1e-10,'first difference')
        truth=time_series(ref)[-1]
        newer=time_series(p)[-1]
        section_a=old['approach_ms']//20
        section_b=old['req_zero_ms']//20
        d=dict(site=s['site'],batch=s['batch'],old_trace=old['trace'],short_trace=s['trace'],
            gap_mm=local(short,long)[0],first_diff_ms=20*first,old_yaw_request=v[2],short_yaw_request=u[2])
        for point,field in [('zero','cmd_zero_ms'),('capture','frame_ms')]:
            t=s[field]
            target,side,_=local(newer[t//20],short)
            when,matched=section(truth,short,section_a,section_b,target)
            d.update({point+'_longitudinal_mm':target,point+'_old_time_ms':when,point+'_old_side_mm':matched,
                      point+'_short_time_ms':t,point+'_short_side_mm':side,
                      point+'_delta_abs_mm':abs(side)-abs(matched)})
        for label,row in (('short',s),('old',old)):
            for key in ('approach_ms','cmd_zero_ms','req_zero_side_mm','frame_side_mm','bound_mm','allow'):
                d[label+'_'+key]=row[key]
        output.append(d)
    require(len(output)==3,'matched V904 scopes')
    return output


def summary(rows):
    seen=[r for r in rows if r['observed']]
    hits=[r for r in seen if not r['allow']]
    edited=[r for r in seen if r['edits']]
    no_frame=[r['reason'] for r in rows if not r['observed']]
    return dict(rows=len(rows),observed=len(seen),without_goal=dict(Counter(no_frame)),
        allowed=sum(r['allow'] for r in seen),signed=sum(r['accepted'] for r in seen),
        causes=dict(Counter(r['verdict'] for r in seen)),failures=len(hits),
        unique_failed_traces=len({r['trace'] for r in hits}),changed=len(edited),
        changed_failed=sum(not r['allow'] for r in edited),changed_allowed=sum(r['allow'] for r in edited),
        prior_max_mm=max(r['prior_error_mm'] for r in seen),fit_max_mm=max(r['fit_error_mm'] for r in seen),
        forward_ticks=sum(r['active_ticks'] for r in seen))


def report(dest,workers):
    require(1<=workers<=3,'workers')
    jobs=tasks()
    with ProcessPoolExecutor(workers) as pool:records=list(pool.map(single,jobs))
    rows=[r for r,_,_ in records]
    points=[p for _,seq,_ in records for p in seq]
    stages=[s for _,_,seq in records for s in seq]
    pairs=compare_v904(rows)
    proof=dict(device=False,new_simulation=False,sealed=PIN,all=summary(rows),
        groups={g:summary([r for r in rows if r['group']==g]) for g in SIZES})
    require(len(points)==7*proof['all']['observed'] and len(stages)==6*proof['all']['observed'],'windows')
    dest.mkdir()
    for name,data in [('首站',rows),('阶段节点',points),('阶段位移',stages),('同位置对照',pairs)]:
        table(dest,name,data)
    proof['tables']={f.name:sha(f) for f in sorted(dest.glob('*.csv'))}
    write(dest/'摘要.json',proof)
    print(proof['all'],flush=True)


if __name__=='__main__':report(Path(sys.argv[1]),int(sys.argv[2]))
