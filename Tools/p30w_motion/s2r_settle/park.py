"""Offline first-leg loss trials, unbroken world and actual local dispatch through a 30 s extension."""
import csv, hashlib, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_initial.sites_run import offline
from s2r_jointloop import mission as m, ramp
from s2r_traction import hold_plant

ROOT=Path(__file__).resolve().parents[3]
TEST=ROOT/'unit_tests'
SOURCE=TEST/'task_p30w_s2r_clock/brake/loss'
MAP=TEST/'task_p30w_s2r_initial/sites_verify/full/地图.json'
TRIALS=TEST/'task_p30w_s2r_settle/park'
N=1500
WHEELS=('FL','FR','RL','RR')
PACKET=m.sight.packet
COLS=('monitor','connected','sensor_stop','fault','eligible','request','command','gyro','wheel_peak','over')
GRAPH=('ms','review','permit','complete','index','stop_effect','alert_effect','still','fault','connected')


def need(ok,label):
    if not ok: raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    cases=json.loads(MAP.read_bytes())
    with (SOURCE/'故障.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    expected={(x,y,k,b) for x in cases for y in ('sr9','fit1') for k in ('gpt','pair_loss') for b in ('fixed','ramp')}
    need(len(rows)==len(expected)==480 and expected=={(r['id'],r['model'],r['mode'],r['brake']) for r in rows},'matrix')
    return [(r,dict(cases[r['id']],name=r['label'],id=r['id'])) for r in rows]


def held(event):
    return bool(event['status']=='REVIEW' and not event['permit'] and not event['complete']
                and event['index']==0 and set(event['effects'])=={'STOP','ALERT'})


def horizontal(v,p):
    # Point velocity at contact in the ground tangent plane (flat maps only).
    return math.hypot(v[3]+v[1]*p[2]-v[2]*p[1], v[4]+v[2]*p[0]-v[0]*p[2])


def slip(w,lookup):
    speeds=np.full(4,np.nan)
    twist=np.empty(6)
    for c in w.data.contact:
        g,k=sorted(c.geom)
        if g!=0 or k not in lookup or c.efc_address<0:continue
        z=lookup[k]
        mj.mj_objectVelocity(w.model,w.data,mj.mjtObj.mjOBJ_GEOM,k,twist,0)
        v=horizontal(twist,c.pos-w.data.geom_xpos[k])
        speeds[z]=v if np.isnan(speeds[z]) else max(speeds[z],v)
    return speeds


def background(origin,start,t,pose,old,c,seed):
    return PACKET(None,None,t,pose,old,c,seed)


def experiment(job):
    base,r,scene=job
    directory=SOURCE/r['brake']/r['file']
    need(sha(directory/'trace.npz')==r['sha'] and sha(directory/'review.json')==r['review'],'source')
    with np.load(directory/'trace.npz') as a:
        saved={k:a[k] for k in ('warm','plant','command','requested','mit','observations','torques','pairs')}
    log=json.loads((directory/'review.json').read_bytes())
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(m.sight,'packet',background))
        ctx.enter_context(patch.object(m.sight,'marker',lambda *args:None))
        if r['brake']=='ramp':
            ctx.enter_context(patch.object(hold_plant,'Hold',ramp.Ramp))
        arrays=simulate(scene,r,saved,log,ctx)
    name=r['file']+'_'+r['brake']+'.npz'
    if base is not None:
        with (base/'轨迹'/name).open('xb') as f:
            np.savez_compressed(f,**arrays)
    print(name,arrays['state'].shape,arrays['graph'].shape,flush=True)
    return name


def simulate(scene,r,old,log,ctx):
    cut=len(old['plant'])
    expiry=int(r['detected_ms'])
    total=cut+N
    sid,mode=r['id'],r['mode']
    w,p=m.setup(scene,'flat',r['model'])
    lookup={w.model.geom(k+'_foot_0').id:i for i,k in enumerate(WHEELS)}
    force_order=[p.ids.index(k) for k in lookup]
    g=m.gc
    counts,tasks=g.plan(scene)
    _,goal,h,inspect=tasks[0]
    need(not inspect and not log['restarts'] and not log['replies'],'expected first leg')
    ag=ctx.enter_context(closing(g.Dispatch(r['file'].replace('_','-'),':memory:',counts)))
    hook=m.Adapter(ag)
    safety=m.Safety()
    cam=m.Sensors(scene,mode,803+int(sid[1:]))
    q,v=w.data.qpos,w.data.qvel
    def state():
        return np.r_[q[:7],v[:6],q[w.qi],v[w.vi]]
    cmd=np.zeros(3)
    for j,t in enumerate(range(-3200,0,20)):
        _,hit=p.step(w,cmd)
        need(not hit and np.array_equal(old['warm'][j],state()[:13]),'warm')
        if t+20<0:cam.update(t+20,w,safety,goal,False)
    history={e['ms']:e for e in log['events']}
    graphs=[];matches=0;permit=False
    S=np.empty((total+1,13))
    S[0]=state()[:13]
    channels=np.empty((total,len(COLS)))
    sliding=np.empty((total,4))
    for i in range(total):
        t=20*i
        start=(t>=600 and t%200==0 and cam.origin is None and math.hypot(*v[:2])>.135 and math.dist(goal,q[:2])>.8)
        blocked,prior=safety.blocked,safety.fault
        est,gz,vision,near,ok=cam.update(t,w,safety,goal,start)
        urgent=(not blocked and safety.blocked) or (not prior and safety.fault)
        need(bool(safety.fault)==(t>=expiry) and (not safety.fault or safety.fault==r['fault']),'unexpected trip')
        if t%200==0 or urgent:
            hook.before(t,safety)
            signal=dict(visible=not vision['unknown'],person=vision['alarm'],occupied=not near,
                        clearance_confirmed=bool(safety.clearance and not safety.fault),
                        healthy=not safety.fault,connected=safety.connected)
            stopped=cam.settle.stop if safety.fault else safety.stop
            e=ag.tick(t,stopped,done=False,**signal)
            hook.after(t,e)
            need(e['index']==0,'unexpected advance')
            permit=e['permit']
            if t<=20*cut:
                orig=history[t]
                need(signal==orig['signal'] and all(orig[k]==val for k,val in e.items()),'prefix dispatch')
                matches+=1
            if t>=expiry:
                graphs.append((t,held(e),permit,e['complete'],e['index'],'STOP' in e['effects'],
                               'ALERT' in e['effects'],stopped,bool(safety.fault),safety.connected))
        enabled=bool(permit and ok and not safety.fault and not safety.blocked and not hook.review)
        target=g.approach(est,goal,h,enabled)
        if enabled and any(target):target=g.variant.adjust('center',est,goal,h,scene['start'],target)
        cmd+=np.clip(np.asarray(target)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
        if i<cut:
            observation=(t,0,est[0],est[1],g.heading(est),gz,safety.stop,safety.blocked,
               safety.since if safety.since is not None else -1,ok,near,vision['block'],vision['early'],
               *vision['pair'],vision['serial'],vision['age_ms'],enabled,bool(safety.fault),safety.connected)
            need(np.array_equal(old['observations'][i],observation),'prefix observation')
            need(np.array_equal(old['command'][i],cmd) and np.array_equal(old['requested'][i],target),'prefix action')
        u,hit=p.step(w,cmd)
        need(not hit and not hasattr(p,'issue') and q[2]>=.25 and 2*(q[4]**2+q[5]**2)<=1-math.cos(math.pi/4),'plant fault')
        if i<cut:
            need(np.array_equal(old['mit'][i],u) and np.array_equal(old['plant'][i],state())
                 and np.array_equal(old['torques'][i],p.effort[-1]),'prefix dynamics')
        S[i+1,:7],S[i+1,7:]=q[:7],v[:6]
        channels[i]=(safety.stop,safety.connected,cam.settle.stop,bool(safety.fault),enabled,
                     np.max(np.abs(target)),np.max(abs(cmd)),gz,p.effort[-1][0],p.effort[-1][2])
        sliding[i]=slip(w,lookup)
    need(matches==len(history) and cam.start==log['start'] and
         np.array_equal(old['pairs'],np.array(cam.cam[:len(old['pairs'])])),'prefix linkage')
    j=expiry//20
    return dict(state=S[j:],channels=channels[j:].astype('f4'),columns=COLS,
                graph=np.asarray(graphs,dtype='i4'),events=GRAPH,slip=sliding[j:].astype('f4'),
                normal=np.asarray(p.load[160+j:],dtype='f4')[:,force_order],wheels=WHEELS,
                detected_ms=expiry,cut_ms=cut*20,source=r['sha'],review=r['review'])


def main():
    offline()
    cases=jobs()
    if sys.argv[1]=='check':
        for i in (0,7,121,342):experiment((None,*cases[i]))
        return
    dest=Path(sys.argv[1])
    dest.mkdir()
    (dest/'轨迹').mkdir()
    design=dict(source=sha(SOURCE/'故障.csv'),maps=sha(MAP),code=sha(Path(__file__)),plan=sha(TRIALS/'plan.md'),
                inputs=[[r['file'],r['brake'],r['sha'],r['review']] for r,_ in cases],ticks=N,
                dependencies={s.__name__:sha(Path(s.__file__)) for s in
                   (m,ramp,hold_plant,m.sight,m.gc,sys.modules[m.gc.Dispatch.__module__],sys.modules['engine'])})
    (dest/'设计.json').write_text(json.dumps(design,ensure_ascii=False,indent=2))
    with ProcessPoolExecutor(6) as pool:
        names=list(pool.map(experiment,[(dest,r,scene) for r,scene in cases]))
    need(len(set(names))==480,'coverage')


if __name__=='__main__':main()
