"""Run the unmodified local shaping law independently of post-start MIT."""
from .earlier import *
from s2r_contact.policy_clock import prior,BRIDGE,LIB
from s2r_contact.policy_closed import cycle
from s2r_sweep.clock_math import switches
def waves(t,is_on):
    if is_on[0] or is_on[-1] or t.shape!=is_on.shape or np.any(np.diff(t)<=0):raise ValueError('truncated')
    return list(zip(t[1+np.flatnonzero(~is_on[:-1]&is_on[1:])],t[1+np.flatnonzero(is_on[:-1]&~is_on[1:])],strict=True))
def contrast(t,v,sg,method,shift):
    chunks=waves(t,v)
    rows=[]
    for s in sg:
        matched=[(a,b) for a,b in chunks if s['on']<=a<s['off']]
        row=dict(method=method,shift_us=shift,clip=s['clip'],segments=len(matched),extra=sum(not any(x['on']<=a<x['off'] for x in sg) for a,b in chunks),
            real_start=s['start'],real_stop=s['stop'])
        if len(matched)==1:a,b=matched[0]
        else:a=b=None
        rows.append(dict(**row,pred_start=a,pred_stop=b,enter_ms=(a-s['start'])/MS if a else None,
            exit_ms=(b-s['stop'])/MS if b else None))
    return rows
def all_times(r,sg):
    cfg=prior.CFG
    require(cfg['cutoff_value']==.05 and cfg['velocity_y_scale']==.4,'profile')
    lo=sg[0]['on']-4000*MS;hi=sg[-1]['off']+400*MS
    cmd=dict(cmd_board_ns=r['cmd_t'],cmd=r['cmd'])
    rows=[]
    for shift in range(0,10000,500):
        t=np.arange(lo+shift*1000,hi,10*MS)
        c=ref.rec.lat.shape(cmd,t,1450,'sync')
        walk,_=cycle(c)
        rows.extend(contrast(t,walk,sg,'sync',shift))
        ix=r['cmd_t'].searchsorted(t-1450000)-1
        u=r['cmd'][ix,1]*cfg['velocity_y_scale']
        rows.extend(contrast(t,u**2>cfg['cutoff_value'],sg,'raw',shift))
    return rows
def full(r,sg):
    lat=ref.rec.lat
    template=ref.rec.sim.archive('CL2')[2]
    start=sg[1]['on']-2620*MS
    t0=lat.real_extra.opening(r['raw_target_send_ns'],r['raw_target'],start)[0]
    tick=lat.causal_grid(t0,start)
    timeline=np.arange(tick,sg[-1]['off']+400*MS,20*MS,dtype='i8')
    a=dict(t=timeline,names=template['names'],params=template['params'],cmd=dict(cmd=r['cmd'],cmd_board_ns=r['cmd_t']))
    z,_,prev=ref.plant.predict('B02',r,a,set())
    require(prev<tick,'initial state')
    print({k:np.shape(v) for k,v in z.items()},flush=True)
    clock=z['tick']
    out=contrast(clock,z['walk'].astype(bool),sg[1:],'policy',-1)
    perm=ref.rec.order(r['joint_names'],a['names'])
    jt,j=r['send_ns'],np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2)
    grid=tick+np.arange(len(z['history']))*STEP
    motion=[]
    for d in sg[1:]:
        lo,hi=d['start'],d['stop']
        with patch.object(ref,'PERIODS',((hi-lo)//MS,)):
            motion+=ref.compare(dict(clip=d['clip'],b_ns=lo,elapsed_ms=(lo-tick)/MS),jt,j,r['raw_imu_send_ns'],r['raw_imu'],grid,z['history'])
    return out,motion,dict(first_ns=int(tick),last_initial_ns=int(prev),samples=len(grid),trace=digest(z['history'],z['mit']))
def run(dest):
    r,parts=lateral();sg=segments(r,parts)
    rows=all_times(r,sg)
    pred,motion,info=full(r,sg)
    dest.mkdir()
    dump(dest/'模式.csv',rows+pred)
    dump(dest/'连续.csv',motion)
    put(dest/'方案.json',dict(**info,code={p.name:sha(p) for p in [Path(__file__),BRIDGE,LIB,HERE/'切换.md']}))
if __name__=='__main__':run(Path(sys.argv[1]))
