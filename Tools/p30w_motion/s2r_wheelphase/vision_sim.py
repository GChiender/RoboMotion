"""Independent sensor emulator and replay branches. The guard sees only arrived messages."""
import copy
from hashlib import sha256
import numpy as np
from .vision_guard import Frame,Map,Health,Watch
from .vision_trigger import require,packet,markers,records,KEYS

CASES=KEYS+('loss','outage','late','replica','old_job','lost_pose','map_outage',
    'stale_map','map_reopen','new_rev','pulse','lying_after','one_clear',
    'joint_miss','blink','between','relabeled')
MISSED=('joint_miss','blink','between','relabeled')
# Cases in which a real obstacle is simulated as still present a second later.
PERSIST=('moving','close','blind','occlusion','lying_after','one_clear','joint_miss','between','relabeled')

class Stream:
    """Already projected ordered rays on the fixed next-leg mask, with fresh timing noise."""
    def __init__(self,scope,free,occupied):
        self.scope=scope
        self.free=free
        self.occupied=occupied
        self.mask=np.ones(free.shape,bool)
        self.seed=int(sha256(scope.encode()).hexdigest()[:12],16)

    @classmethod
    def station(cls,probe):
        # Static layouts. Strip prior +/-5 mm dither before generating each new frame.
        def grid(kind):
            sample=probe.images[kind][0][probe.mask].astype(np.int16)
            base=np.rint(sample/100.).astype(np.int16)*100
            require(np.max(abs(base-sample))<=5,'unexpected height')
            return base[None,:]
        free=grid('free')
        require(np.array_equal(free,grid('narrow')),'ray gap')
        obstacle=grid('block')
        require(np.all(free==3600) and np.count_nonzero(obstacle==2600)==16,'ray coverage')
        return cls(probe.scope,free,obstacle)

    def sample(self,case,cap,first,onset=None):
        i=(cap-first)//20
        due=cap+20
        initial=i==0
        # The simulated obstacle is present for a pulse, a sustained interval,
        # or not visible to this sensor. Do not pass the script to Watch.
        if onset is None:onset=first-19
        returned=visible(case,cap,onset)
        if case in ('lying_after','occlusion'):returned=initial
        if case=='one_clear':returned=i!=1
        base=self.occupied if returned else self.free
        if case=='outage' or (initial and case in ('loss','late')):
            # A packet arriving at due+1 is already ineligible at this scheduler check.
            return None,''
        timestamp=cap-20 if initial and case=='replica' else cap
        scope='obsolete' if initial and case=='old_job' else self.scope
        seed=first-20 if case=='relabeled' else timestamp
        rng=np.random.default_rng(self.seed+seed)
        img=(base+rng.integers(-5,6,size=base.shape,dtype=np.int16)).astype(np.uint16)
        if initial and case=='occlusion':img[:]=0
        return Frame(scope,timestamp,due,img),sha256(img.tobytes()).hexdigest()[:16]

    def layer(self,case,now,i,rev):
        if case=='map_outage':return None
        stamp=now-20 if case=='stale_map' and i==0 else now
        if case=='map_reopen':return Map(self.scope,stamp,1 if i==0 else 2,i==0)
        return Map(self.scope,stamp,2 if case=='new_rev' else rev,False)

def run_branch(clean,source,case,start,valid,rev):
    """Fork a previously checked prefix before the affected command. No future trajectory argument."""
    require(clean.now==start and clean.first_ms<0 and case in CASES,'prefix')
    g=copy.copy(clean)
    ticks=[]
    restarts=0
    instant=triple=-1
    nclear=0
    for i in range(51):
        cap=start+i*20
        now=cap+20
        frame,digest=source.sample(case,cap,start)
        # Only the first heartbeat can refer to the recorded run. After that, isolated
        # synthetic inputs probe the latch, with no claim of real pose or standstill.
        live=valid if i==0 else True
        health=Health(g.scope,now,live and not (i==0 and case=='lost_pose'))
        layer=source.layer(case,now,i,rev if i==0 else 0)
        result=g.step(now,layer,health,frame)
        if g.first_ms>=0:
            restarts+=int(result=='continue')
            nclear=nclear+1 if g.clear_now else 0
            if nclear and instant<0:instant=now
            if nclear>=3 and triple<0:triple=now
        ticks.append(dict(case=case,i=i,now_ms=now,delivered=int(frame is not None),
                          image_prefix=digest,rev=layer.rev if layer else -1,health=int(health.valid),
                          clear_now=int(g.clear_now),action=result))
    return dict(stop_ms=g.first_ms,reason=g.first_reason or 'no_alarm',would_resume_ms=instant,
                three_ms=triple,restarts=restarts),ticks

def replay(probe,info,q,st,move,close,gap):
    start=probe.start+600
    plan=markers(probe,info,move,close,gap)
    firsts={x['case']:x['onset_ms'] for x in plan}
    stream=Stream.station(probe)
    live=Watch(probe.scope,start,0,stream.mask)
    jobs=[]
    ticks=[]
    fork={}
    for name in CASES:
        onset=firsts.get(name,move+1)
        cap,due=packet(onset)
        require(0<=cap<int(st[-1,0]),'untriggered scene')
        fork.setdefault(cap,[]).append((name,onset))
    digest=sha256()
    site=info['site']
    for k,r in enumerate(st):
        now=int(r[0])
        cap=now-20
        valid=bool(r[6]==0)
        rev=int(r[7])
        if cap==move:phase=phase_sweep(live,stream,site,move)
        for name,onset in fork.get(cap,[]):
            result,history=run_branch(live,stream,name,cap,valid,rev)
            ticks.extend(dict(site=site,**x) for x in history)
            stop=result['stop_ms']
            # The archived state at now and command at now-20 precede any stop request.
            require(int(q[k,0])==cap and live.now==cap,'prefix clock')
            jobs.append(dict(site=site,case=name,onset_ms=onset,capture_ms=cap,first_check_ms=now,
                **result,latency_ms=stop-onset if stop>=0 else -1,prior_command_ms=cap,
                prior_cmd_mps=float(np.hypot(q[k,2],q[k,3])),prior_yaw_rps=float(q[k,4]),
                observed_prefix_ticks=k+1,prior_sensor_sha=digest.hexdigest(),
                persistent=int(name in PERSIST),false_one=int(name in PERSIST and result['would_resume_ms']>=0),
                false_three=int(name in PERSIST and result['three_ms']>=0)))
        # This is the separate unperturbed branch only.
        frame,key=stream.sample('normal',cap,start)
        require(live.step(now,Map(probe.scope,now,rev,False),Health(probe.scope,now,valid),frame)=='continue','base')
        digest.update((str(now)+' '+key+'\n').encode())
    require(len(jobs)==len(CASES),'branches')
    for command in plan:
        r=next(r for r in jobs if r['case']==command['case'])
        require(all(r[k]==command[k] for k in ('stop_ms','capture_ms','reason','onset_ms')),'marker')
    origin=dict(site=site,scope=probe.scope,commit_ms=start,move_ms=move,close_ms=close,close_gap_m=gap,
                end_ms=int(st[-1,0]),baseline_ticks=len(st),ray_count=stream.free.size,
                nominal_digest=digest.hexdigest(),trace_sha=info['trace_sha'],log_sha=info['log_sha'])
    return origin,jobs,ticks,plan,phase

def matrix():
    sites=[]
    jobs=[]
    ticks=[]
    plan=[]
    sweep=[]
    for inputs in records():
        s,j,h,p,phase=replay(*inputs)
        sweep.extend(phase)
        sites.append(s)
        jobs.extend(j)
        ticks.extend(h)
        plan.extend(p)
    summary=[]
    for case in CASES:
        rows=[r for r in jobs if r['case']==case]
        require(len(rows)==34 and all((r['stop_ms']<0)==(case in MISSED) and r['restarts']==0 for r in rows),'audit')
        summary.append(dict(case=case,n=len(rows),stops=sum(r['stop_ms']>=0 for r in rows),
            min_latency_ms=min(r['latency_ms'] for r in rows),max_latency_ms=max(r['latency_ms'] for r in rows),
            one=sum(r['would_resume_ms']>=0 for r in rows),three=sum(r['three_ms']>=0 for r in rows),
            false_one=sum(r['false_one'] for r in rows),false_three=sum(r['false_three'] for r in rows),
            restarts=sum(r['restarts'] for r in rows)))
    return sites,jobs,ticks,plan,summary,sweep

def visible(case,t,change):
    if t<change:return False
    if case=='blink':return t<change+10
    if case=='pulse':return t<change+20
    return case in ('moving','blind','close')

def phase_sweep(clean,stream,site,move):
    rows=[]
    require(clean.now==move,'sweep anchor')
    for ms in range(20):
        g=copy.copy(clean)
        onset=move+ms
        for cap in (move,move+20):
            frame,_=stream.sample('moving',cap,move,onset=onset)
            now=cap+20
            if g.step(now,Map(g.scope,now,0,False),Health(g.scope,now,True),frame)=='stop':break
        require(g.first_ms>=0,'missed')
        rows.append(dict(site=site,phase_ms=ms,onset_ms=onset,stop_ms=g.first_ms,latency_ms=g.first_ms-onset))
    return rows
