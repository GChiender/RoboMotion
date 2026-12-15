"""Post-run, multi-clock scoring. Never imported by the simulation controller."""
import math
import numpy as np
from s2r_impact import spacing
from s2r_async.ground_score import yaw
from s2r_sweep import envelope
from s2r_blind.audit import scores
from .experiment import require,sha,load,folder,deliver,packets,approach,interlock

def lead(mask,entry,end):
    """Quiet duration up to entry with a penalty for motion inside the protected window."""
    if not (0<entry<end<=20*len(mask)):raise ValueError('incomplete interval')
    active=np.flatnonzero(mask[:math.ceil(end/20)])
    return entry-(int(active[-1])+1)*20 if len(active) else float(entry)

def world(c,q,speed_ms):
    t=np.arange(len(q))*.5
    X,Y,on=spacing.world(c,t-c['at'])
    x,y,h=c['anchor']
    u=t-(c['at']+c['start'])
    early=(u<0)&(u>=-speed_ms)&c['target']
    v=(-.72+1.03*u[early]/speed_ms)*c['side']
    X[early]=x+c['distance']*np.cos(h)-v*np.sin(h)
    Y[early]=y+c['distance']*np.sin(h)+v*np.cos(h)
    live=on|early
    dx=X-q[:,0];dy=Y-q[:,1]
    a=yaw(q)
    f=dx*np.cos(a)+dy*np.sin(a)
    l=dy*np.cos(a)-dx*np.sin(a)
    zone=(np.round(f,2)>=-.4)&(np.round(f,2)<=1.9)&(np.abs(np.round(l,2))<=.84)
    g=spacing.gap(f,l)
    def entry(z):
        hits=np.flatnonzero(z)
        return .5*int(hits[0]) if len(hits) else None
    return entry(live&zone),entry(on&zone),live&zone,float(1000*g[live].min()) if live.any() else None

def verify_message_log(link,c,site,name,times):
    rx=interlock.Receiver(site,duplicate=name not in ('single','medium','fast'))
    read=deliver(packets(site,c,name))
    require(len(times)<=len(link)<=len(times)+1,'stream length')
    warn=fail=None
    for i,(t,stamp,ok,fault,raw,allowed) in enumerate(link):
        require(t==i*20 and ok==rx.step(t,read(t)) and rx.stamp==stamp and fault==rx.fault and
          not(allowed and not ok),'veto log')
        if fault and fail is None:fail=t
        if not fault and not ok and warn is None:warn=t
    return warn,fail

def assess(root,d,rec):
    j=rec['job']
    batch,name,s,k,a=j
    cfg=d['cfg'];c=cfg['conditions'][k][s]
    base=folder(root,j)/k/a
    p,=base.glob('mask/alert/**/'+s+'_sr9_flat_clean/trace.npz')
    rel=p.relative_to(root.parent).as_posix()
    log=p.with_name('review.json')
    hold=p.parents[1]/'hold.npz'
    link=base/(s+'-link.json')
    pose=base/(s+'-body.npz')
    r=rec['record']
    require(r==load(base/(s+'-run.json')) and (s,k,a)==(r['site'],r['kind'],r['arm'])
            and sha(p)==r['record']['trace'] and sha(pose)==r['pose'] and sha(link)==rec['link'],'record')
    with np.load(p) as z:
        q=np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
        o=z['observations'];req=z['requested'];cmd=z['command']
        n=len(o);t=np.arange(n)*20
        require(np.array_equal(t,o[:,0]) and len(q)==n+1 and np.isfinite(o).all() and
           z['mit'].shape==(n,16,6) and np.isfinite(z['mit']).all() and
           np.isfinite(z['torques']).all(),'controller')
        prev=np.vstack([np.zeros((1,3)),cmd[:-1]])
        np.testing.assert_allclose(cmd,prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),atol=1e-12,rtol=0)
    end=n*20
    with np.load(pose) as z:
        body=z['q']
        require(len(body)==min(d['horizon'],end)*2+1 and np.isfinite(body).all()
            and np.array_equal(q[:len(body[::40])],body[::40]),'0.5ms poses')
    with np.load(hold) as z:
        peak=z['peak_xy'][160:];spin=z['peak_spin'][160:]
        require(len(peak)==len(spin)==n and np.isfinite(peak+spin).all() and
                min(peak.min(),spin.min())>=0,'unobserved motion')
    with np.load(base/'mask/alert'/(s+'-rgb.npz')) as frames:
        rgb=frames['rgb']
        ms,lens,flag,vote=frames['clock'].T
        require(np.array_equal((flag,vote),scores(rgb,True)) and np.array_equal(lens,np.arange(len(lens))%2)
            and np.array_equal(ms,100*(np.arange(len(ms))//2)) and
            ms[-1]>=min(end,d['horizon'])-100,'RGB')
    linkrows=load(link)
    warning,fail=verify_message_log(linkrows,c,s,name,t)
    np.testing.assert_array_equal(o[:,10],[row[4] for row in linkrows[:n]])
    journal=load(log);events=journal['events']
    mt=np.array([u['ms'] for u in events])
    require(mt[0]==0 and min(np.diff(mt))>0 and max(np.diff(mt))<=200,'graph clock')
    ix=np.searchsorted(mt,t,'right')-1
    up=np.array([u['status'] in ('ACCEPTED','RUNNING') for u in events])
    pre=up[ix];permit=np.array([u['permit'] for u in events])[ix]
    exe=o[:,17].astype(bool)
    require(np.array_equal(up,[u['upstream'] for u in events]) and (permit<=pre).all() and
       (exe<=permit).all() and not req[~exe].any() and
       not exe[~np.array([r[2] for r in linkrows[:n]])].any(),'motion authority')
    restarts=journal['restarts']
    resumed={u['ms'] for u in events if 'RESUME' in u['effects'] and u['proof']=='relocalized'}
    for b,e,z in restarts:
        require(e in resumed and z>=b and e-z>=2000 and e-b<8000 and
          not pre[b//20:e//20].any() and not exe[b//20:e//20].any(),'unconfirmed restart')
    reason=journal['reason']
    done=reason=='complete'
    checks=journal['checks'];reply=journal['replies']
    ids=[u['id'] for u in reply if u['accepted']]
    panels=sum(u['expected']==u['predicted'] and u['action_id'] in ids for u in checks)
    signed=len(ids)
    require(len(set(ids))==signed and (not done or (len(journal['tasks'])==signed and
        events[-1]['status']=='COMPLETED' and sorted(u['station'] for u in checks)==[1,2,3])),'receipts')
    home=1000.*float(np.linalg.norm(q[-1,:2]-cfg['maps'][s]['start']))
    heading=float(np.rad2deg(yaw(q[-1])))
    swept=envelope.sweep(q,x=4.6,low=3.6,high=7.6)
    dist=envelope.static_clearance(q,cfg['maps'][s],radius=.67)['distance_m']
    docked=bool(home<=80 and abs(heading)<=5.)
    gate=bool(done and panels==3 and docked and swept['clear'] and dist>=.67)
    physical=(peak>.01)|(spin>.05)
    masks=dict(upstream=pre,graph=permit,enabled=exe,cmd=cmd.any(axis=1),body=physical)
    entry,old,inside,gap=world(c,body,approach(name))
    hit=c['target']
    at=c['start']+c['at'] if hit else None
    full=bool(hit and end>=at+3980 and len(body)>=(at+3980)*2+1)
    row=dict(batch=batch,name=name,site=s,kind=k,reason=reason,complete=int(done),end_ms=end,
             panels=panels,signed=signed,steps=len(journal['tasks']),home_mm=home,heading_deg=heading,
             docked=int(docked),swept=int(swept['clear']),wall_m=dist,gap_mm=gap,warning_ms=warning,
             failure_ms=fail,appearance_ms=at,entry_ms=entry,original_entry_ms=old,
             restarts=len(restarts),resume_ms=restarts[0][1] if restarts else None,frames=len(ms)//2,
             covered=int(full),device=0,source=rel,trace=sha(p),log=sha(log),link=sha(link),pose=sha(pose),peaks=sha(hold))
    weights=inside[:-1].reshape(-1,40).sum(axis=1)*.5
    early=[];fixed=[];legacy=[]
    for key,mask in masks.items():
        quiet=lambda start:lead(mask,start,at+3980) if full and start is not None else None
        a1=quiet(entry);a2=quiet(min(at,entry) if entry is not None else at);a3=quiet(old)
        early.append(a1);fixed.append(a2);legacy.append(a3)
        row[key+'_lead_ms']=a1
        row[key+'_fixed_ms']=a2
        row[key+'_overlap_ms']=float(weights[mask[:len(weights)]].sum())
    def passed(values):
        return int(min(values)>=500) if None not in values else None
    row.update(clean500=passed(early),strict500=passed(fixed),old500=passed(legacy),
        still500=passed(early[2:]),stopped500=passed(fixed[2:]),zero_overlap=int(not any(row[k+'_overlap_ms'] for k in masks)),
        passed=int(gate and ((full and gap is not None and gap>0 and passed(fixed) and warning is not None)
                  if hit else not restarts and warning is None and fail is None)),
        denied=int(bool(fail is not None and events[-1]['status']=='REVIEW' and not pre[fail//20:].any()
                  and not exe[fail//20:].any() and not cmd[-1].any() and not physical[-1])))
    return row
