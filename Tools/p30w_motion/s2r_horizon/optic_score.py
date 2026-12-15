"""Intervals from direct optical observations drive comparison. Scale learned on D1 single laps only."""
from pathlib import Path
import sys,json
import numpy as np
from .optic_extract import old,read,table,require,PRIOR,dump,f,offline,hashes,verify,code


def gain(records):
    a=[abs(x['sr9']) for x in records if x['batch']=='D1' and x['turns']==1]
    require(a and np.isfinite(a).all() and min(a)>0,'missing development')
    return 360/float(np.median(a))


def integral(t,v,a,b,limit,step=False):
    """Exact integration of piecewise-linear rates or left-held setpoints."""
    require(t[0]<=a<b<=t[-1],'coverage')
    i=int(np.searchsorted(t,a,'right')-1)
    j=int(np.searchsorted(t,b))
    u=t[i:j+1]
    x=v[i:j+1]
    require(np.isfinite(x).all() and np.all((np.diff(u)>0)&(np.diff(u)<=limit)),'gap')
    left=np.maximum(a,u[:-1]);right=np.minimum(b,u[1:])
    speed=x[:-1]
    if not step:
        speed=speed+(x[1:]-x[:-1])*(.5*((left-u[:-1])+(right-u[:-1]))/np.diff(u))
    return float(np.dot(speed,(right-left)*1.e-9))


WHEELS=['FL_foot_joint','RL_foot_joint','FR_foot_joint','RR_foot_joint']


def differential(names,y):
    axis=list(names)
    require(len(set(axis))==16 and len(axis)==16 and y.shape[1]==16,'joints')
    return y[:,[axis.index(k) for k in WHEELS]]@np.array([-.5,-.5,.5,.5])


def wheels(batch):
    with np.load(f.RAW/'主操作段_原频率.npz') as raw:
        n=raw['joint_names']
        require(raw['state_fields'][1]==raw['target_fields'][1]=='velocity' and raw['cmd_fields'][2]=='yaw','fields')
        signals=dict(speed=(raw['state_board_ns'],differential(n,raw['state'][:,:,1]),3000000,False),
                     mit=(raw['target_board_ns'],differential(n,raw['target'][:,:,1]),6000000,True),
                     cmd=(raw['cmd_board_ns'],raw['cmd'][:,2],41000000,True),
                     pad=(raw['gamepad_board_ns'],raw['gamepad'][:,2],61000000,True))
    for name in old.MODELS:
        src=PRIOR.parent.parent/'原厂策略闭环/步态分解01/闭环'/(batch+'_'+name+'.npz')
        with np.load(src) as z:
            names=z['axis_names']
            pred=differential(z['joint_names'],z['predict'])
            require(np.array_equal(differential(names,z['sim'][:,26:42]),pred),'axes')
            signals[name+'_speed']=(z['board'],pred,20000000,False)
            signals[name+'_mit']=(z['tick_ns'],differential(names,z['sim_mit'][:,:,1]),10000000,True)
    return signals


def result(a,b,ref,rate):
    vals={key:float(f(b)-f(a)) for key,f in ref.items()}
    vals['scaled']=vals['sr9']*rate
    return vals


def laps(batch,ref):
    rows=[]
    for row in read(PRIOR/'双路回环.csv'):
        if old.group(row['event'])!=batch:continue
        t0,t1=int(row['start_ns']),int(row['return_ns'])
        vals=result(t0,t1,ref,1.)
        rows.append(dict(batch=batch,event=int(row['event']),turns=int(row['turns']),
                    seq=int(row['i']),visual=int(row['degree']),**vals))
    return rows


def clean(row):
    return float(row['angle']) if row['angle'] else None


def score(out,batch,ref,rate):
    signals=wheels(batch)
    d=out/batch
    rows=read(d/'端点.csv')
    pairs={(int(z['event']),z['phase'],z['camera']):z for z in rows}
    avg=[];detail=[];sweep=[]
    for event,phase,cam in pairs:
        if cam!=f.CAMS[0]:continue
        lr=[pairs[event,phase,s] for s in f.CAMS]
        require(lr[0]['i']==lr[1]['i'] and lr[0]['j']==lr[1]['j'],'unmatched')
        data=[]
        for r in lr:
            a,b=int(r['t0']),int(r['t1'])
            data.append(result(a,b,ref,rate))
            for key,(t,v,lim,hold) in signals.items():
                data[-1][key]=integral(t,v,a,b,lim,hold)
            detail.append(dict(**r,**data[-1]))
        optical=[clean(row) for row in lr]
        delta=optical[0]-optical[1] if None not in optical else None
        mean=float(np.mean(optical)) if None not in optical else None
        good=all(z['status']=='ok' for z in lr) and abs(delta)<=1.
        q=dict(event=event,phase=phase,i=lr[0]['i'],j=lr[0]['j'],valid=int(good),
               visual=mean,disagree=delta,v0=optical[0],v2=optical[1])
        for key in data[0]:
            q[key]=.5*(data[0][key]+data[1][key])
            if key in (*ref,'scaled'):q[key+'_error']=q[key]-mean if mean is not None else None
        avg.append(q)
        for shift in (-100,-50,-20,0,11,20,50,100):
            try:
                test=[result(int(r['t0'])+shift*1000000,int(r['t1'])+shift*1000000,ref,rate) for r in lr]
            except ValueError:
                test=None
            sweep.append(dict(event=event,phase=phase,offset_ms=shift,valid=int(good),visual=mean,
                 **{k:.5*(test[0][k]+test[1][k]) if test else None for k in (*ref,'scaled')}))
    table(d/'逐侧.csv',detail)
    table(d/'同点.csv',avg)
    table(d/'时移.csv',sweep)
    for r in avg:
        if not r['phase'].startswith('after'):
            print(*(r[k] for k in ('event','phase','valid')),*(round(r[k],3) if r[k]!=None else None
                for k in ('visual','disagree','imu','sr9','scaled','selected','speed','sr9_speed','mit','sr9_mit')))


def main(out,batch):
    if batch=='D2':verify(out)
    ref=old.references(PRIOR,True)[0][batch]
    rows=laps(batch,ref)
    rate=gain(rows) if batch=='D1' else json.loads((out/'冻结.json').read_text())['rate']
    print('sr9 multiplier',rate)
    for row in rows:row['scaled']=row['sr9']*rate
    table(out/batch/'跨圈.csv',rows)
    score(out,batch,ref,rate)
    if batch=='D1':
        dump(out/'冻结.json',dict(files=hashes(out),code=code(),sources=f.digest(PRIOR/'计分来源.json'),
                              visual=old.LOCK,rate=rate))
    else:
        a={r['sha256'] for r in read(out/'D1/来源.csv')}
        b={r['sha256'] for r in read(out/'D2/来源.csv')}
        require(a.isdisjoint(b),'frame overlap')


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]),sys.argv[2])
