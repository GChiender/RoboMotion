"""No retiming: all errors use archived board times. Weak phase and unverified support flagged separately."""
from pathlib import Path
import json,sys
import numpy as np
from .phase import (MS,TRAIN,TEST,LEGS,WHEELS,LIMIT,part,frequency,contact,sha,write,require,csv_out)
from .phase_period import decomposition,phasor,paired,windows
from .phase_predict import KINDS


def pieces(a,b):
    return decomposition(a,b)


def joined(z,g):
    avg=lambda k:float(np.mean(z[k][g]))
    total=avg('mse')
    pct=lambda k:100.*avg(k)/total if total>1.e-14 else None
    return dict(rmse=np.sqrt(total),bias_pct=pct('bias2'),spectrum_pct=pct('spectrum2'),phase_pct=pct('phase2'),
        phase_1to4_pct=pct('band_phase2'),scale_pct=pct('scale2'),shape_pct=pct('shape2'),
        std_obs=np.sqrt(avg('std_real')**2+np.var(z['std_real'][g])),
        std_est=np.sqrt(avg('std_prediction')**2+np.var(z['std_prediction'][g])))


def meanpast(t,y,clock):
    j=t.searchsorted(clock,'right')
    i=t.searchsorted(clock-20*MS,'right')
    require(np.all(j>i),'empty past')
    s=np.vstack([np.zeros(y.shape[1]),np.cumsum(y,axis=0)])
    return (s[j]-s[i])/(j-i)[:,None]


def events(t,z):
    """Consecutive 20 ms below/above 35N. Simulation events only."""
    mask=(z>=35).astype(int)
    runs=np.flatnonzero(np.diff(mask)==1)+1
    result=[]
    for j in runs:
        if j>=10 and j+10<=len(t) and mask[j:j+10].all() and not mask[j-10:j].any():
            result.append(t[j])
    return np.array(result,dtype=t.dtype)


def load_metrics(x,z,edge,name,key):
    lo=max(x['t'][0],edge[0]+1000*MS)
    hi=min(x['t'][-1],edge[1]-1000*MS)
    active=(x['t']>=lo)&(x['t']<hi)
    t=x['t'][active]; labels=x['label'][active]
    nt=z['normal_time']; normal=z['normal_N']
    nx=nt.searchsorted(t,'right')-1
    require(nx.min()>=0 and max(t-nt[nx])<2*MS,'asof')
    load=normal[nx]>=35.
    taps=(nt>=lo)&(nt<hi)
    b=z['board']
    inside=(b>=lo+20*MS)&(b<hi)
    grid=b[inside]
    actual=meanpast(t,x['balance'][active],grid)
    simulated=meanpast(nt,normal,grid)
    f=frequency(z['actual'][inside][:,WHEELS])
    ff=frequency(z['predict'][inside][:,WHEELS])
    sec=(grid-grid[0])*1e-9
    loadphase=paired(phasor(sec,actual,f),phasor(sec,simulated,f))
    speedphase=paired(phasor(sec,z['actual'][inside][:,WHEELS],f),phasor(sec,z['predict'][inside][:,WHEELS],f))
    out=[]
    for j,w in enumerate(contact.LEGS):
        valid=labels[:,j]!=0
        high=labels[:,j]==1
        low=labels[:,j]==-1
        hit=int(sum(high&load[:,j])); correct=int(sum(low&~load[:,j]))
        count=int(sum(valid))
        times=events(nt[taps],normal[taps,j])
        out.append(dict(source=name,model=key,wheel=w,n=len(t),classified=count,
              high=int(high.sum()),low=int(low.sum()),sim_high=int(load[:,j].sum()),
              hit=hit,correct_low=correct,agreement=float((hit+correct)/count) if count else None,
              simulated_rises=len(times),hz_median=1e9/np.median(np.diff(times)) if len(times)>2 else None,
              measured_wheel_hz=f,predicted_wheel_hz=ff,speed_drift=speedphase[j]['drift_deg'],**loadphase[j]))
    return out


def one(n,k,z,predict,kind):
    t=z['board'];y=z['actual']
    masks=windows(t,z['edges'])
    labels=dict(source=n,model=k,kind=kind)
    records=[];avg=[];modes=[]
    for window,sel in masks.items():
        if n.startswith('CR'):window=window.replace('L_','R_')
        common=dict(labels,window=window,n=int(sum(sel)),start_ns=int(t[sel][0]),end_ns=int(t[sel][-1]))
        x,s=y[sel],predict[sel]
        scores=pieces(x,s)
        if window.endswith('center'):
            tt=(t[sel]-t[sel][0])*1.e-9
            f=frequency(x[:,WHEELS])
            fp=frequency(s[:,WHEELS]) if np.max(s[:,WHEELS].std(axis=0))>1.e-6 else None
            ph=paired(phasor(tt,x,f),phasor(tt,s,f))
            for i,joint in enumerate(contact.NAMES):
                modes.append(dict(common,joint=joint,real_wheel_hz=f,predicted_wheel_hz=fp,**ph[i]))
        for i,joint in enumerate(contact.NAMES):
            records.append(dict(common,joint=joint,rmse=float(np.sqrt(scores['mse'][i])),
               limit=LIMIT[i],within=int(scores['mse'][i]<=LIMIT[i]**2),**{a:v[i] for a,v in scores.items()}))
        for group,idx in [('leg',LEGS),('wheel',WHEELS)]:
            avg.append(dict(common,group=group,**joined(scores,idx)))
    return records,avg,modes


def run(src,folder,out):
    out.mkdir()
    plan=json.loads((folder/'checks.json').read_text())
    require(plan['frozen']==sha(folder/'bank.json'),'frozen')
    rows=json.loads((folder/'train.json').read_text())+plan['results']
    groups=[[],[],[]];loads=[]
    for r in rows:
        n=r['source'];k=r['model'];d=folder/r['file']
        require(sha(d)==r['sha256'],'unexpected simulation trace')
        z=dict(np.load(d))
        results=[one(n,k,z,z['predict'],'dynamics')]
        if k=='sr9':
            u=dict(np.load(folder/(n+'_output.npz')))
            np.testing.assert_array_equal(u['t'],z['board'])
            results.extend(one(n,m,z,u[m],'output') for m in KINDS)
        for series in results:
            for dst,extra in zip(groups,series):dst.extend(extra)
        for i,edge in enumerate(z['edges']):
            name=n+('LR'[i]) if n[0]=='D' else n
            f=src/(name+'.npz')
            require(sha(f)==json.loads((src/'inputs.json').read_text())['data'][name]['sha256'],'load source')
            x=dict(np.load(f))
            loads+=load_metrics(x,z,edge,name,k)
    csv_out(out/'支撑.csv',loads)
    for label,items in zip(['逐轴','分解','相位'],groups):
        csv_out(out/(label+'.csv'),items)
    fields=['source','model','stable','leg','wheel','gyro','yaw','tilt','peak_deg','drift_m','worst_leg','worst_wheel','final_yaw','passed']
    csv_out(out/'物理.csv',[{k:r[k] for k in fields} for r in rows])
    write(out/'counts.json',dict(fields=['逐轴','分解','相位','支撑','物理'],sizes=[len(v) for v in groups+[loads,rows]],
          checks=sha(folder/'checks.json'),code=sha(Path(__file__)),span='original times, no shifting'))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
