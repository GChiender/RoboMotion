"""Evaluate board-time residuals, energy, load and relative rim kinematics."""
from pathlib import Path
import json,csv,sys
import numpy as np
from . import rr_rim
from .rr_replay import check
from .rr_fit import evaluate
from .rr_roll import c,s,e,g,p,q,NEED

def first(t,x):
    i=np.flatnonzero(x)
    return t[i[0]] if len(i) else None

def probe(z,mode,key,r):
    time=r['state_ns']/1.e6
    t=p.td[:-1]/1.e6
    contact=z[mode+'_contact']
    state=r['state']
    dense=z[mode+'_dense']
    speed=g.sample(p.td,dense[:,38:42],r['state_ns'])
    rows=[]
    for band,l,u in [('first',0,20),('early',20,80),('late',80,200),('all',0,200)]:
        sel=(t>=l)&(t<u)
        jp=(time>l)&(time<=u)
        for i,axis in enumerate(z['axes'][-4:]):
            gap,N,long2,lat2,power=contact[sel,i].T
            use=N>0
            def rms(moment):
                x=np.sqrt(np.divide(moment,N,out=np.zeros_like(moment),where=use))
                return c.weighted(x,N)
            tau=state[jp,8+i,2]
            above=abs(tau)>=15
            delay=first(time[jp][:-1],above[1:]&above[:-1])
            v=state[jp,12+i,1];pred=speed[jp,i]
            idx=np.argmax(abs(pred-v))
            row=dict(**key,band=band,axis=axis,load_ms=first(t[sel],N>1.),calf_pair_ms=delay,
                 impulse_Ns=N.sum()*.0005,peak_N=max(N),duty=np.mean(N>1.),gap0_mm=gap[0]*1e3,
                 longitudinal_mps=rms(long2),lateral_mps=rms(lat2),net_loss_J=power.sum()*.0005,
                 q_rail=int((abs(state[jp,12+i,0])>=12.49).sum()),samples=len(v),
                 peak_err_ms=time[jp][idx],real_at_peak=v[idx],sim_at_peak=pred[idx],
                 rmse=s.RMS(v-pred),calf_peak=max(abs(tau)))
            rows.append(row)
    return rows

def totals(records,axes,modes):
    summary=[]
    for group,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        for m in modes:
            a=[r for r in records if r['mode']==m and r['case']in cases]
            NEED(len(a)==4,'count')
            row=dict(group=group,mode=m)
            for k in a[0]:
                if k not in ('case','mode'):
                    reduce=np.sum if k in ('first','later','clipped') else np.mean
                    row[k]=reduce([r[k]for r in a])
            b=[v for v in axes if v['band']=='all' and v['case'] in cases and v['mode']==m]
            for name,suffix in [('leg',('hip_joint','thigh_joint','calf_joint')),('wheel','foot_joint'),
                         ('rr','RR_foot_joint'),('gyro',('wx','wy','wz'))]:
                sel=[v for v in b if v['axis'].endswith(suffix)]
                row[name+'_ok']=sum(v['passed'] for v in sel)
                row[name+'_peak']=max(v['peak']for v in sel)
            summary.append(row)
            print(group,m,*[round(row[f],6)for f in ('rr','wheel','leg','gyro','tilt_deg','mit','mit_wheel','gap60')],
                  *[row[f+'_ok'] for f in ('rr','wheel','leg','gyro')])
    return summary

def run(o,main,old,out):
    sel=check(out);modes=sel['modes']
    w=p.s.world().world
    rows=[];axes=[];bands=[];ticks=[];contacts=[];rims=[]
    with (out/'开发误差.csv').open(encoding='utf-8-sig')as f:
        dev={(v['case'],v['mode']):v for v in csv.DictReader(f)}
    for group,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        for a,ax,bn,tk,z,r in evaluate(o,main,old,out/group,cases,modes):
            k,m=a['case'],a['mode']
            if group=='dev':
                prior=dev[k,m]
                NEED(all(float(v)==float(prior[f]) for f,v in a.items()if f not in ('case','mode')),'probe drift')
            key=dict(case=k,mode=m)
            contacts.extend(probe(z,m,key,r))
            if m=='base':
                with (out/group/(k+'_real.npz')).open('xb')as f:np.savez_compressed(f,**r)
                t,gaps,uncal=rr_rim.reconstruct(w,z,r)
            pred=rr_rim.forecast(w,z,m,t)
            a['rr_relative_mm']=s.RMS(gaps[:,3]-pred[:,3])
            a['rear_relative_mps']=s.RMS(gaps[:,4]-pred[:,4])
            for i,ms in enumerate(t/1.e6):
                rim=dict(**key,ms=ms)
                for tag,vals in [('sensed',gaps),('uncal',uncal),('sim',pred)]:
                    rim.update({tag+'_'+axis:v for axis,v in zip(('FL_mm','FR_mm','RL_mm','RR_mm',
                                                            'RL_RR_mps','FR_RR_mps'),vals[i])})
                rims.append(rim)
            rows.append(a);axes.extend(ax);bands.extend(bn);ticks.extend(tk)
    lookup={(v['case'],v['band'],v['axis']):v for v in axes if v['mode']=='base'}
    for v in axes:
        ref=lookup[v['case'],v['band'],v['axis']]
        v.update(delta=v['rmse']-ref['rmse'],lost=int(ref['passed']>v['passed']),gained=int(ref['passed']<v['passed']))
    total=totals(rows,axes,modes)
    for name,data in [('各次',rows),('逐轴',axes),('分段',bands),('逐拍',ticks),('轮地',contacts),
                      ('相对轮缘',rims),('汇总',total)]:
        e.table(out/(name+'.csv'),data)
    e.write(out/'结果.json',dict(selected=sel['best'][0],review=list(q.REVIEW),dev=list(q.TRAIN),
          summary=total,files={f.relative_to(out).as_posix():e.sha(f)for f in sorted(out.rglob('*')) if f.is_file() and f.suffix in ('.npz','.csv','.json')},
          code={f.name:e.sha(f) for f in [Path(__file__).with_name('rr_'+n+'.py') for n in ('core','fit','replay','report','rim','roll')]}))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
