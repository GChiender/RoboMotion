"""Re-evaluate frozen C controller records. All warps are post hoc only."""
from pathlib import Path
from itertools import islice,zip_longest
from unittest.mock import patch
from collections import defaultdict
import csv,hashlib,json,sys
import numpy as np
from s2r_rebound import real_source as src,real_run
from .gait_math import modes,grid,rises,pairs,warped,NAMES,B

BASE=Path(__file__).resolve().parents[3]/'unit_tests'
ROOT=BASE/'task_p30w_s2r_hipphase/gait'
PREV=BASE/'task_p30w_s2r_rebound'
PINS={'real/正式/事件.csv':'35231b51e1032a6f5d545dc2336404f1eb9d21a70b918d18f2838dc31ce5b24d',
      'main/回溯/计算/偏移.csv':'7481df2b9fb8b9f2d98f8689d58eadd4840ab776023190f95e245cb1e76eba11',
      'SHA256SUMS':'4ebb958cc64107bed425569fa292aabab930da58a54d6ff8ed7f9b6840a17943'}
CHANNELS={'qdiag':('q',3,.015),'ufront':('u',2,.06),'udiag':('u',3,.06),'wy':('w',1,.05)}
HIPS=('FL','FR','RL','RR')
M=src.M

def read(name):
    with (PREV/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def rmse(x):
    return float(np.sqrt(np.mean(x*x)))

def native(rows,base,k,t,x,y):
    labels=('X','Y','Z') if k=='w' else HIPS
    signals=[('axis',labels,x,y)]
    if k!='w':
        signals.append(('mode',NAMES,modes(x),modes(y)))
        np.testing.assert_allclose(np.mean((x-y)**2),np.mean((modes(x)-modes(y))**2,axis=0).sum(),rtol=1e-10)
    for kind,names,actual,sim in signals:
        total=np.sum((sim-actual)**2)
        for label,l,r in zip(names,actual.T,sim.T,strict=True):
            d=r-l
            rows.append(dict(**base,signal=k,kind=kind,channel=label,n=len(t),first_ns=t[0],last_ns=t[-1],
                 bias=d.mean(),rmse=rmse(d),error_sd=d.std(),real_sd=l.std(),sim_sd=r.std(),
                 corr=np.corrcoef(l,r)[0,1] if min(l.std(),r.std())>0 else None,
                 error_share=(d@d)/total if total else None,bias_share=d.mean()**2/np.mean(d**2) if d.any() else None))

def cycles(table,base,x):
    accepted={}
    for name,(k,i,th) in CHANNELS.items():
        for width in (35,55,75):
            for mul in (.75,1.,1.25):
                a,b=[rises(v[:,i],th*mul,width) for v in x[k]]
                status,p=pairs(a,b)
                key=dict(**base,reference=name,width_ms=width,threshold=th*mul,scale=mul,
                         state=status,real_n=len(a),sim_n=len(b),paired=len(p))
                valid=status in ('ok','tail')
                if valid:
                    d=np.array(p)
                    lag=d[:,1]-d[:,0]
                    period=np.diff(d,axis=0)
                    pr,ps=period.mean(axis=0)
                table['灵敏度'].append(dict(**key,first_ms=lag[0] if valid else None,last_ms=lag[-1] if valid else None,
                    growth_ms=lag[-1]-lag[0] if valid else None,real_cycle_ms=pr if valid else None,
                    sim_cycle_ms=ps if valid else None,real_hz=1000/pr if valid else None,sim_hz=1000/ps if valid else None))
                if width!=55 or mul!=1:continue
                if valid:accepted[name]=p
                for n,(r,s) in enumerate(zip_longest(a,b)):
                    dr=r-a[n-1] if n and r is not None else None
                    ds=s-b[n-1] if n and s is not None else None
                    both=valid and n<len(p)
                    table['逐周期'].append(dict(**key,ordinal=n+1,real_ms=r,sim_ms=s,
                         real_interval_ms=dr,sim_interval_ms=ds,lag_ms=s-r if both else None,
                         growth_ms=ds-dr if both and n else None))
    return accepted

def diagnosis(rows,base,t,x,ref,p):
    delta=p[0][1]-p[0][0]
    use=(t>=p[0][0])&(t<=p[-1][0])&(t+delta>=t[0])&(t+delta<=t[-1])
    time=t[use]
    first,full=warped(time,p)
    for k,(r,s) in x.items():
        if k=='u' and ref=='ufront':continue
        def score(stamps):
            assert t[0]<=stamps[0] and stamps[-1]<=t[-1]
            y=s[np.searchsorted(t,stamps,'right')-1] if k=='u' else np.stack([np.interp(stamps,t,u) for u in s.T],axis=1)
            d=y-r[use]
            if k=='w':return dict(zip(('X','Y','Z'),map(rmse,d.T)))
            return dict(all4=rmse(d@B),**dict(zip(NAMES,map(rmse,d.T))),**dict(zip(HIPS,map(rmse,(d@B).T))))
        raw,shift,phase=map(score,[time,first,full])
        for ch in raw:
            rows.append(dict(**base,reference=ref,signal=k,channel=ch,n=len(time),first_ms=time[0],last_ms=time[-1],
                         raw_rmse=raw[ch],initial_rmse=shift[ch],posthoc_rmse=phase[ch]))

def analyse(job,meta,prev,table):
    clip,r,a,perm,rows,files=job
    with patch.object(src,'HERE',ROOT):
        (e,),z,_=src.forecast(job)
    h=z['history']
    sig=real_run.digest(h,z['mit'])
    on,off=e['on'],e['off']
    assert sig==meta[clip]['forecast'] and (on,off)==tuple(int(meta[clip][k]) for k in ['on','off'])
    assert list(a['names'][:4])==[j+'_hip_joint' for j in HIPS]
    t=np.arange(on,off,5*M)
    clock=a['t'][0]+np.arange(len(h))*src.STEP
    streams={'q':(r['send_ns'],r['q'][:,perm[:4]],4*M,clock,h[:,10:14],src.STEP),
             'u':(r['raw_target_send_ns'],r['raw_target'][:,perm[:4],0],4*M,z['tick'],z['mit'][:,:4,0],10*M),
             'w':(r['raw_imu_send_ns'],r['raw_imu'][:,3:6],10*M,clock,h[:,7:10],src.STEP)}
    base=dict(clip=clip,motion=e['kind'])
    span=dict(**base,on_ns=on,off_ns=off,duration_ms=(off-on)/M,forecast=sig)
    x={}
    for k,(rt,rx,rl,st,sx,sl) in streams.items():
        keep=(rt>=on)&(rt<off)
        tr=rt[keep]
        y=grid(st,sx,tr,sl)
        native(table['原始'],base,k,tr,rx[keep],y)
        if k=='q':
            for j,u in enumerate(a['names'][:4]):
                old=prev[(clip,u)]
                assert int(old['n'])==len(tr) and abs(float(old['q_rmse'])-rmse(y[:,j]-rx[keep,j]))<1.e-12
        span[k+'_n']=len(tr)
        span[k+'_max_ms']=np.diff(tr).max()/M
        x[k]=[v if k=='w' else modes(v) for v in (grid(rt,rx,t,rl),grid(st,sx,t,sl))]
    cmd=r['cmd_t']
    span['cmd_max_ms']=np.diff(cmd[(cmd>=on)&(cmd<=off)]).max()/M
    table['输入'].append(span)
    times=(t-on)//M
    for j,v in enumerate(t):
        item=dict(**base,board_ns=v,elapsed_ms=times[j])
        for k,(l,s) in x.items():
            for i,name in enumerate(NAMES if k!='w' else 'XYZ'):
                item['real_'+k+'_'+name]=l[j,i]
                item['sim_'+k+'_'+name]=s[j,i]
        table['同刻'].append(item)
    good=cycles(table,base,x)
    for ref in ('qdiag','ufront'):
        if ref in good:diagnosis(table['相位诊断'],base,times,x,ref,good[ref])
    print(clip,e['kind'],len(t),flush=True)

def run(dest):
    if not __debug__:raise RuntimeError('assertions required')
    if dest.resolve().parent!=ROOT:raise ValueError('output directory')
    dest.mkdir()
    for name,digest in PINS.items():assert hashlib.sha256((PREV/name).read_bytes()).hexdigest()==digest,name
    meta={r['clip']:r for r in read('real/正式/事件.csv') if r['session']=='C'}
    prev={(r['clip'],r['joint']):r for r in read('main/回溯/计算/偏移.csv') if r['phase']=='running'}
    table=defaultdict(list)
    for job in islice(src.cases(),8):
        analyse(job,meta,prev,table)
    assert len(meta)==8 and {r['clip'] for r in table['输入']}==set(meta)
    for name,rows in table.items():
        with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    counts={k:len(v) for k,v in table.items()}
    with (dest/'摘要.json').open('x',encoding='utf-8') as f:
        json.dump(dict(source=PINS,session='C',variant='SR9/full',purpose='historical development',
                       rows=counts,channels=CHANNELS,checks=dict(forecast=8,native_rmse=32)),f,ensure_ascii=False,indent=2)
    print(counts)
if __name__=='__main__':run(Path(sys.argv[1]))
