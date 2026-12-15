"""Fixed diagnostic alternative, plus sign, baseline and split checks on all contrast peaks."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
import sys,json
from . import pulse as r
from .grid import require,sha,write,csv_out,body,plant,W,cached,TRAIN,CHECK,windows,st


def increments(t,edge,x):
    q=t.searchsorted(edge)
    ix=(q-4)//100
    j=q[:,None]+r.BINS-100*ix[:,None]
    require(ix.min()>=0 and ix.max()<len(x) and j.min()>=1 and j.max()<=100,'reset')
    return x[ix[:,None],j]-x[ix[:,None],j-1]


def peaks(du,obs,dt):
    c=r.contrast(du,obs)
    loc=c[3:].argmax(axis=0)+3
    amp=c[loc,np.arange(len(loc))]
    good=amp>np.abs(c[:3]).max(axis=0)
    return loc,np.median(dt,axis=0)[loc],good


def one(args):
    src,base,pace,out,n=args
    p=base/'连续激励'/(n+'.npz')
    with np.load(p) as z:sig=dict(z)
    x=cached(src,n)
    config=json.loads((base/'接触辨识/frozen.json').read_text())['top']
    with np.load(pace/'实录'/(n+'.npz')) as f:
        np.testing.assert_array_equal(x['t'],f['t'])
        z=f['z']
    ix=windows(x)
    details=[]
    for key in ('contact','shared'):
        bot,par=plant(W,config)
        if key=='shared':
            for joint in st.dyn.JOINTS:par[joint]['delay_ms']=5.5
        seq=[r.drive(bot,par,x,i,z[i]) for i in ix]
        for j,label in enumerate(['velocity','torque']):
            y=np.array([v[j] for a,v in seq])
            values=increments(x['t'],sig['edge_ns'],y)
            if key=='contact':np.testing.assert_array_equal(values,sig[key+'_'+label])
            sig[key+'_'+label]=values
        err=np.array([a for a,v in seq]).reshape(-1,16)
        if key=='contact':
            with np.load(base/'综合复核'/(n+'_z.npz')) as f:np.testing.assert_array_equal(err,f['q_or_v_error'])
        torque=np.array([v[1][1:] for a,v in seq]).reshape(-1,16)-x['state'][1:len(err)+1,:,2]
        vel=np.array([v[0][1:] for a,v in seq]).reshape(-1,16)-x['state'][1:len(err)+1,:,1]
        sig[key+'_torque_error']=torque
        sig[key+'_feedback_error']=err
        if key=='shared':
            from unittest.mock import patch
            def segment(i):
                with patch.object(body,'estimate',lambda m,d:z[i]):
                    return body.segment(bot,par,x,i,100,True,False)
            trace=body.join([segment(i) for i in ix])
            np.testing.assert_array_equal(err,trace['q_or_v_error'])
        else:
            with np.load(base/'综合复核'/(n+'_z.npz')) as f:trace=dict(f)
        details.append(dict(source=n,model=key,leg_torque=float(np.mean(torque[:,body.LEGS]**2)**.5),
                         leg_speed=float(np.mean(vel[:,body.LEGS]**2)**.5),**body.summary(trace)))
    du=sig['effort']
    dt=sig['elapsed_ms']
    rows=[]
    for k in ['measured','sr9','contact','shared']:
        for channel in ['torque','velocity']:
            y=sig[k+'_'+channel]
            loc,ms,ok=peaks(du,y,dt)
            halves=[peaks(du[h],y[h],dt[h]) for h in np.array_split(np.arange(len(du)),2)]
            for j,joint in enumerate(st.dyn.JOINTS):
                a,b=halves
                reason='usable'
                if not ok[j]:reason='weak_or_nonpositive'
                elif not (a[2][j] and b[2][j]):reason='weak_half'
                elif abs(a[0][j]-b[0][j])>1:reason='split_disagreement'
                rows.append(dict(source=n,model=k,channel=channel,joint=joint,n=len(du),offset=int(r.BINS[loc[j]]),
                                 all_ms=ms[j],first_ms=a[1][j],second_ms=b[1][j],status=reason,
                                 accepted_ms=ms[j] if reason=='usable' else None))
    with (out/(n+'.npz')).open('xb') as f:
        np.savez_compressed(f,**{k:v for k,v in sig.items() if k.startswith('shared_') or k.endswith('_error')})
    return details,rows


def run(src,base,pace,out):
    out.mkdir()
    write(out/'design.json',dict(script=sha(Path(__file__)),input=sha(base/'连续激励/design.json'),shared_ms=5.5,
          screening='All three positive and stronger than pre-window, split peaks at most one bin apart'))
    with ProcessPoolExecutor(max_workers=8) as pool:ans=list(pool.map(one,[(src,base,pace,out,n) for n in TRAIN+CHECK]))
    rows=sum([r for a,r in ans],[])
    items=sum([a for a,r in ans],[])
    csv_out(out/'对照.csv',items)
    csv_out(out/'峰值筛查.csv',rows)
    for a in items:print(a['source'],a['model'],*[round(a[k],5) for k in ('leg_torque','leg_speed','position','speed','gyro','tilt','passed')])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
