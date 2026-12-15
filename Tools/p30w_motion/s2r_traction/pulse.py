"""Publication-grid impulse association. Not an isolated-step or actuator delay estimate."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json
from pathlib import Path
import numpy as np
from .grid import require,sha,write,csv_out,body,plant,cached,TRAIN,CHECK,windows,st

BINS=np.arange(-3,9)
MS=1000000


def isolation(t):
    require(len(t)>0 and np.all(np.diff(t)>0),'edge order')
    return [False,*list(np.diff(t)>30*MS)]


def contrast(u,x):
    require(x.shape==(len(u),len(BINS),u.shape[1]) and np.isfinite(x).all(),'contrast')
    energy=(u*u).sum(axis=0)
    require((energy>0).all(),'excitation')
    return np.einsum('ij,ikj->kj',u,x)/energy


def effort(v,q,dq):
    pos,vel,ff,kp,kd,cap=v.transpose(2,0,1)
    return np.clip(ff+kp*(pos-q)+kd*(vel-dq),-cap,cap)


def drive(bot,par,x,start,seed):
    direct=body.D.simulate
    taps=[]
    t=x['t'][start:start+101]
    def sample(*args):
        s=direct(*args)
        tick=s['t_ns']-t[0]
        axes=np.array([np.interp(t-t[0],tick,z) for z in s['dq'].T]).T
        # The simulated effort is held until the next physics tick, including at command changes.
        tau=s['tau'][tick.searchsorted(t-t[0],'right')-1]
        taps.append((axes,tau))
        return s
    with patch.object(body.D,'simulate',sample),patch.object(body,'estimate',lambda m,d:seed):
        tr=body.segment(bot,par,x,start,100,seed is not None,False)
    return tr['q_or_v_error'],taps[0]


def task(job):
    src,folder,pace,out,name=job
    x=cached(src,name)
    changed=(np.abs(np.diff(x['u'],axis=0))>1e-9).any(2)
    require(np.all(changed==changed[:,:1]),'not synchronized')
    ids=np.flatnonzero(changed[:,0])+1
    tc=x['tc'][ids]
    require(not any(isolation(tc)),'isolated change needs direct estimate')
    a=x['t']
    inside=(tc>=a[0])&(tc<a[-1])
    q=a.searchsorted(tc)
    i=q[:,None]+BINS
    ok=(i[:,0]>0)&(i[:,-1]<len(a))
    ok &= ((q-4)//100==(q+8-1)//100)&(q+8<=len(windows(x))*100)
    ok &= a[i[:,-1].clip(max=len(a)-1)]<np.r_[tc[1:],tc[-1]]
    ok &= inside
    ids=ids[ok]
    p=q[ok]-1
    i=i[ok]
    require((np.diff(a)>0).all() and np.diff(a).max()<=4*MS,'clock')
    cmd=lambda z:effort(x['u'][z],x['state'][p,:,0],x['state'][p,:,1])
    du=cmd(ids)-cmd(ids-1)
    dt=(a[i]-x['tc'][ids,None])/MS
    mid=np.median(dt,axis=0)
    require(np.all((dt[:,3]>=0)&(dt[:,2]<0)),'release')
    models=json.loads((folder/'接触辨识/frozen.json').read_text())['models']
    with np.load(pace/'实录'/(name+'.npz')) as f:
        np.testing.assert_array_equal(a,f['t'])
        z=f['z']
    fields=dict(edge_ns=x['tc'][ids],elapsed_ms=dt,effort=du)
    series={'measured':(x['state'][:,:,1],x['state'][:,:,2])}
    for key in ('sr9','contact'):
        bot,par=plant(*models[key])
        traces=[]
        for j in windows(x):
            traces.append(drive(bot,par,x,j,None if key=='sr9' else z[j]))
        file=folder/('接触辨识/'+name+'_sr9.npz' if key=='sr9' else '综合复核/'+name+'_z.npz')
        with np.load(file) as f:np.testing.assert_array_equal(f['q_or_v_error'],np.concatenate([r for r,v in traces]))
        # Keep both boundary observations distinct. No differentiation across a reset.
        ix=(q[ok]-4)//100
        ji=i-100*ix[:,None]
        require(ji.min()>=1 and ji.max()<=100,'reset')
        series[key]=tuple(np.stack([v[k] for r,v in traces])[ix[:,None,None],ji[:,:,None]-[1,0]] for k in (0,1))
    rows=[]
    for key,pair in series.items():
        for channel,v in zip(['velocity','torque'],pair):
            y=v[i]-v[i-1] if key=='measured' else v[:,:,1]-v[:,:,0]
            fields[key+'_'+channel]=y
            c=contrast(du,y)
            halves=[contrast(du[m],y[m]) for m in np.array_split(np.arange(len(du)),2)]
            for j,joint in enumerate(st.dyn.JOINTS):
                peak=lambda s:int(s[3:,j].argmax()+3)
                k=peak(c)
                rows.append(dict(source=name,model=key,channel=channel,joint=joint,changes=int(inside.sum()),
                    isolated=0,n=len(du),offset=int(BINS[k]),peak_ms=mid[k],p10_ms=np.quantile(dt[:,k],.1),
                    p90_ms=np.quantile(dt[:,k],.9),projection=c[k,j],pre_abs=max(abs(c[:3,j])),
                    first_ms=mid[peak(halves[0])],last_ms=mid[peak(halves[1])]))
    with (out/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**fields)
    return rows


def run(src,folder,pace,out):
    out.mkdir()
    write(out/'design.json',dict(code=sha(Path(__file__)),bins=BINS.tolist(),isolation_ms=30,
        clock='board',model=sha(folder/'接触辨识/frozen.json'),unit='torque or speed increment per command effort step'))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=sum(pool.map(task,[(src,folder,pace,out,n) for n in TRAIN+CHECK]),[])
    csv_out(out/'逐轴峰值.csv',rows)
    for n in TRAIN+CHECK:
        q=[r for r in rows if r['source']==n]
        print(n,q[0]['changes'],q[0]['n'])
        for meas in ['torque','velocity']:
            for group in (False,True):
                print(meas,'wheel' if group else 'leg',*[round(np.median([r['peak_ms'] for r in q
                   if r['joint'].endswith('foot_joint')==group and r['model']==k and r['channel']==meas]),2)
                     for k in ('measured','sr9','contact')])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
