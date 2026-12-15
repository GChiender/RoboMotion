"""Sensitivity of wheel support on the P30W historical sit sequence."""
import sys,copy,json,itertools,hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_transfer import stand as st,gravity,lag,onset,native_trace
from s2r_transfer.stand import sha,write,MS,require
from s2r_rgb.contact_static import Geometry

GRID=list(itertools.product((1,3,10,30,100),(.005,.010,.015,.020),(.55,.70,.90)))
BASE=(100,.005,.70)
TRAIN=('A0','B6')
TEST=('C79','C184','D27')


def modify(bot,p):
    require(p in GRID,'outside support grid')
    ratio,sec,mu=p
    m=copy.copy(bot.model)
    require(m.opt.impratio==100. and m.opt.cone==1 and m.geom(0).name=='floor'
          and np.all(m.geom_priority==0) and np.all(m.geom_solmix==1.) and m.geom(0).solref[0]==.005,'baseline')
    m.opt.impratio=ratio
    for leg in ('FL','RL','FR','RR'):
        g=m.geom(leg+'_foot_0')
        require(g.solref[0]==.005 and g.friction[0]==.7,'wrong wheels')
        g.solref[0]=sec*2-.005
        g.friction[0]=mu
    return replace(bot,model=m)


def width(m,q):
    require(q.ndim==2 and q.shape[1]==16 and len(q) and np.all(np.isfinite(q)),'layout')
    geo=Geometry(m)
    require([m.geom(i).name for i in geo.geoms]==[l+'_foot_0' for l in ('FL','RL','FR','RR')],'wheel order')
    y=np.array([geo(x)[0][:,1] for x in q])
    return y[:,:2]-y[:,2:]


def rank(rows):
    require(len(rows),'empty')
    if any(x['depth_mm']>10. for x in rows):return None
    norms=[]
    good=0
    count=0
    for x in rows:
        for v in x['scores'].values():
            axes,passed=st.gate(v)
            count+=16-axes
            norms.append(max(max(v['leg_rad'])/.02,max(v['wheel_rad_s'])/.15,max(v['gyro_rad_s'])/.05,
                        v['gravity_rmse_deg'],v['gravity_max_deg']/3))
        good+=sum(bool(z['pair'] and z['pair']['interval_within_4ms']) for z in x['edges']['release'])
    return sum(d>1 for d in norms),count,-good,max(norms),sum(norms)/len(norms)


def setup(src,n):
    w,spans,urdf=st.read_case(src/'跨场原片',n)
    phases=spans[-2:]
    obs,short,proof=st.prepare(w,phases)
    hist=st.dyn.inputs(dict(w,t0_ns=short[0],t1_ns=short[1]),history_ns=12*MS)
    st.check_heart(w['raw_target'][hist[7]:hist[7]+len(hist[3]),:,6])
    proof['extended_sha256']=hashlib.sha256(hist[3].tobytes()+hist[4].tobytes()).hexdigest()
    old=json.loads((src/'等效滞后'/(n+'_lag6.json')).read_text())
    require(proof==old['proof'],'history')
    c,bots=st._load(st.SOURCE)
    require(c['urdf_sha256']==urdf,'urdf')
    bot=onset.change(bots['ref_j'],(.002,.89))
    mount=gravity.static(w,phases[0][1],bot.model)
    require(mount['until_ns']<=hist[0] and mount['last_rx_ns']<w['mono_ns'][w['send_ns'].searchsorted(hist[0])],'future')
    R=np.asarray(mount['sensor_to_body'])
    par=lag.config(c['effective_parameters'],6)
    return w,phases,obs,hist,proof,bot,R,par


def simulate(bot,hist,R,par):
    depth=[]
    step=mj.mj_step
    def trace(m,d):
        step(m,d)
        depth.append(-d.contact.dist.min(initial=0.))
    with patch.object(mj,'mj_step',trace):
        sim=st.dyn.simulate(bot,*hist[:2],gravity.initial(hist[2],R),*hist[3:5],parameters=par)
    sim=gravity.sensor(sim,R)
    lag=st.dyn.parameter_arrays(par)[0]
    native_trace.validate(sim,hist[3],lag)
    require(len(depth)+1==len(sim['t_ns']),'missing steps')
    return sim,np.array(depth)


def measure(w,phases,sim,model):
    a=phases[0][1]
    t=w['send_ns']-a
    sel=np.arange(t.searchsorted(0),t.searchsorted(phases[-1][1]-a),5)
    tk=t[sel]
    observed=width(model,w['q'][sel])
    predicted=width(model,np.array([np.interp(tk,sim['t_ns']-a,axis) for axis in sim['q'].T]).T)
    return dict(width_time_ns=tk,real_width_m=observed,sim_width_m=predicted)


def replay(src,n,p,out,tag,alter=None):
    w,phases,obs,hist,proof,bot,R,par=setup(src,n)
    if alter is None:bot=modify(bot,p)
    else:bot,par=alter(bot,par,p)
    sim,depth=simulate(bot,hist,R,par)
    if tag=='original':
        with np.load(src/'等效滞后'/(n+'_lag6.npz')) as prev:
            for k,x in sim.items():np.testing.assert_array_equal(prev[k],x)
    vals,edges,_=st.score_one(w,phases,obs,hist,sim)
    geom=measure(w,phases,sim,bot.model)
    rms=(geom['real_width_m']-geom['sim_width_m'])*1000
    row=dict(segment=n,model=tag,params=p,proof=proof,scores=vals,edges=edges,
        width_mm=np.sqrt(np.mean(rms*rms,axis=0)).tolist(),depth_mm=float(depth.max()*1000))
    if out:
        stem=n+'_'+tag
        file=out/(stem+'.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,**sim,**geom,depth_m=depth,sensor_to_body=R,command=hist[4],
                    release_ns=np.int64(phases[-1][1]),cmd_board_ns=hist[3],
                    lag_ns=st.dyn.parameter_arrays(par)[0],target_fields=st.dyn.TARGET_FIELDS)
        write(out/(stem+'.json'),dict(row,trace_sha256=sha(file)))
    return row


def one(args):
    return replay(*args)


def report(rows):
    for x in rows:
        v=x['scores']
        pairs=[e['pair'] for e in x['edges']['release'] if e['pair']]
        print(x['segment'],x['model'],np.round(x['width_mm'],2),
              [(y['passed_axes'],int(y['passed']),round(max(y['leg_rad']),4),
               round(max(y['gyro_rad_s']),4),round(y['gravity_rmse_deg'],3)) for y in v.values()],
              sum(p['interval_within_4ms'] for p in pairs),len(pairs),round(x['depth_mm'],2),flush=True)


def run(src,out):
    out.mkdir()
    write(out/'plan.json',dict(source=sha(src/'SHA256SUMS'),script=sha(Path(__file__)),
        columns=['impratio','contact_time_s','wheel_mu'],grid=GRID,train=TRAIN,check=TEST))
    with ProcessPoolExecutor(max_workers=8) as pool:
        train=list(pool.map(one,[(src,n,p,None,'train') for p in GRID for n in TRAIN]))
        scores=[]
        for i,p in enumerate(GRID):
            rows=train[2*i:2*i+2]
            score=rank(rows)
            if score is not None:scores.append((score,float(np.mean([x['width_mm'] for x in rows])),p))
        best=min(scores)[2]
        diagnostic=min(scores,key=lambda r:r[1])[2]
        print('choice',best,diagnostic,'admitted',len(scores),flush=True)
        write(out/'frozen.json',dict(train=train,scores=scores,best=best,width=diagnostic))
        choices=[(BASE,'original'),(best,'best'),(diagnostic,'width')]
        final=list(pool.map(one,[(src,n,p,out,k) for n in TRAIN+TEST for p,k in choices]))
    for r in final:
        if r['segment'] in TRAIN:require(dict(r,model='train') in train,'repeat changed')
    st.tables(out,final)
    report(final)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
