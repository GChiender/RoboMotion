"""Development probes in the unmodified plant. No machine transport."""
from concurrent.futures import ProcessPoolExecutor
from s2r_arrival import pulse
from s2r_frontier.surface import sample
from .pose_fork import g, archive, np, inputs, start, rig, state, require, summarize


def rollout(src, first, count, gain, profile, threshold=.025, duration=0):
    task = src['tasks'][int(src['obs'][first, 1])]
    n=duration or int(src['duration'][first])
    w,p=start(src,first)
    keeper=pulse.controller()('ramp')
    keeper.xy.extend(map(tuple,src['obs'][first-5:first,2:4]))
    call=w.actor.step
    last=src['raw'][first-1]
    change=0.
    peak=0.
    def act(omega,down,q,v,cmd):
        nonlocal change,peak
        y=call(omega,down,q,v,cmd)
        if j+1<n:
            y[:12,0]=last+(y[:12,0]-last)*((j+1)/n)
        change+=omega[2]*.02
        d=np.clip(gain*np.sign(change)*max(0.,abs(change)-threshold),-.030,.030)
        if profile=='hip':y[:4,0]+=d*np.array([1.,1.,-1.,-1.])
        if profile=='thigh':y[4:8,0]+=d*np.array([-1.,1.,-1.,1.])
        if profile=='calf':y[8:12,0]+=d*np.array([-1.,1.,-1.,1.])
        peak=max(abs(d),peak)
        keeper.observe(*delivered,task[1],task[2])
        return keeper.apply(cmd,q[-4:],v[-4:],y)
    w.actor.step=act
    vals=[state(w)];mit=[]
    for j in range(count):
        delivered=sample(w)
        y,hit=p.step(w,np.zeros(3))
        require(not hit and not hasattr(p,'issue'),'contact')
        vals.append(state(w));mit.append(y)
    y=np.asarray(mit)
    x=np.asarray(vals)
    return dict(gain=gain,profile=profile,threshold=threshold, duration=int(n),peak=peak,
                max_state_delta=np.max(abs(x-src['records'][first-1:first+count])),
                max_mit_delta=np.max(abs(y-src['target'][first:first+count])),
                **summarize(x,[*task[1], task[2]]))


def sweep(args):
    site, first, end, phase = args
    src = inputs(site, '单穿', 'shift')
    old = int(src['duration'][first])
    if phase == 'duration':
        options = [(0., 'base', .025, n) for n in (3,4,5,6,7,8,9,10,12,14,18,24)]
    elif phase == 'joint':
        options = [(v, a, .025, old) for a in ('hip','thigh','calf') for v in (-.7,-.45,-.2,.2,.45,.7)]
    elif phase == 'threshold':
        options = [(v,'hip',b,old) for b in (.035,.04,.045) for v in (.4,.6,.8,1.,1.2)]
    else:
        raise ValueError('phase')
    with rig():
        return [dict(site=site, phase=phase, old=old, **rollout(src, first, end-first, *args)) for args in options]


def collect(events):
    jobs = [(e['site'], e['zero_ms']//20, e['end_ms']//20, phase)
            for e in events if e['group']=='单穿' and e['site'] in ('W105','W112')
            for phase in ('duration', 'joint', 'threshold')]
    with ProcessPoolExecutor(5) as pool:
        return [row for batch in pool.map(sweep,jobs) for row in batch]
