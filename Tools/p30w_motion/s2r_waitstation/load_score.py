"""Offline scoring, separately from the forward physics run."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from s2r_station.lateral_math import held,compare,MS
from s2r_station.timing_math import response
from s2r_wheelhold.roll import real,sim
from .load_trace import TURNS,LATERAL,TRIALS,BATCH,DYN,roll,lat,require,sha,HERE,WHEELS,BASE,PIN
from .load_math import roll_moment,sustained

def oldfile(k,p,table):
    root=HERE/'校验'
    if p==DYN:root=root/'变速'
    if k in TURNS:
        return (root/'转向' if p==DYN else root)/'转向.csv'
    return root/(k[0]+'移')/(table+'.csv')

def reference(k,p,z):
    f=oldfile(k,p,'预测')
    row,=[r for r in real.load_rows(f) if r['clip']==k and r['arm']==p]
    for col in ('state_sha','mit_sha','se2_sha','sensor_sha','load_sha','previous'):
        alias='signal_sha' if k in LATERAL and col=='load_sha' else col
        require(str(z[col])==row[alias],k+' '+p+' '+col)
    return row

def edges(k,p,r,a,z,on,off,stamp):
    mask=(r['send_ns']>=on-500*MS)&(r['send_ns']<off)
    jt=r['send_ns'][mask]
    order=[list(r['joint_names']).index(s) for s in a['names'][-4:]]
    dq=r['dq'][mask][:,order]
    pred=held(stamp,z['history'][:,38:],jt,sim.STEP)
    mt=r['raw_target_send_ns']
    enter=mt[(mt>=on)&(r['raw_target'][:,3,4]==3)][0]
    mt=mt[(mt>=on)&(mt<off)]
    enter_sim=mt[held(z['tick'],z['mit'][:,12,4],mt,10*MS)==3][0]
    refs={r['channel']:r for r in real.load_rows(oldfile(k,p,'边沿')) if r['clip']==k and r['arm']==p} if p in ('SR9',DYN) else {}
    out=[]
    for j,axis in enumerate([*a['names'][-4:],'wheels']):
        def detect(x,mode):
            y=abs(x).max(1) if j==4 else abs(x[:,j])
            d=response(jt,y,on,min(mode+300*MS,off),4*MS)
            return d, int(np.sign(x[jt.searchsorted(d['first_ns']),j])) if j<4 and d['status']=='observed' else None
        left,ls=detect(dq,enter)
        right,rs=detect(pred,enter_sim)
        lo,hi,err,result=compare(left,right)
        row=dict(clip=k,arm=p,wheel=axis[:2] if j<4 else 'any',real_ms=left.get('hi_ms'),
              sim_ms=right.get('hi_ms'),real_status=left['status'],sim_status=right['status'],
              error_ms=err,low_ms=lo,high_ms=hi,screen=result,real_sign=ls,sim_sign=rs,
              before_switch=int(right.get('first_ns',off)<enter_sim))
        for key,series in [("sim",pred),("real",dq)]:
            early=(jt>=on)&(jt<on+300*MS)
            speed=abs(series).max(1) if j==4 else series[:,j]
            row[key+"_entry_triplet"]=sustained(speed[early])
        if refs:require(float(refs[axis]['error_ms'])==err,'edge check')
        out.append(row)
    return out

def phases(t,k,r,marker):
    if k in LATERAL:
        on,off=int(marker['start_ns']),int(marker['stop_ns'])
        for key,lo,hi in [('idle',on-500*MS,on),('entry',on,on+300*MS),('active',on+300*MS,off),
                          ('stop',off,t[-1]+1),('post',on,t[-1]+1)]:
            yield key,(t>=lo)&(t<hi)
    else:
        i=np.searchsorted(r['cmd_t'],t,'right')-1
        require(i.min()>=0,'command')
        yaw=r['cmd'][i,2]
        for key,mask in [('positive',yaw>0),('negative',yaw<0),('idle',yaw==0),('whole',np.ones(len(t),bool))]:
            if mask.any():yield key,mask

def forces(z,j,sel):
    i,w=z['ij'].T
    keep=(w==j)&sel[i]
    n,f,l,u,v,a,b=z['vals'][keep].T
    steps=int(sum(sel))
    require(steps>0 and n.sum()>0,'no support')
    def avg(x):return float(n@x/n.sum())
    def mean(x):return x.sum()/steps
    return dict(contact_steps=len(np.unique(i[keep][n>0])),normal_N=mean(n),forward_N=mean(f),left_N=mean(l),
        abs_forward_N=mean(abs(f)),abs_left_N=mean(abs(l)),
        rolling_mps=avg(u),lateral_mps=avg(v),abs_rolling_mps=avg(abs(u)),abs_lateral_mps=avg(abs(v)),
        rolling_positive=avg(u>0),lateral_positive=avg(v>0),
        rolling_J=a.sum()*.0005,lateral_J=b.sum()*.0005,friction_J=(a+b).sum()*.0005,
        moment_Nm=np.mean(z['torque'][sel,j]),moment_abs_Nm=np.mean(abs(z['torque'][sel,j])))

def analyze(k,p,z,inputs,out):
    if k in LATERAL:
        marker=inputs[2][k]
        r,a,_=lat.extract(inputs[0],marker,inputs[1],2620)
    else:
        marker=None
        r,a,_=roll.ds.ref.source(k)
    t=a['t']
    tx=t[0]+np.arange(len(z['history']))*sim.STEP
    np.testing.assert_array_equal(z['t'],t)
    require(z['previous']<t[0] and z['moment']==roll_moment(p) and len(t)*40==len(tx),'clock')
    ref=reference(k,p,z) if p in ('SR9',DYN) else None
    require(real.fingerprint(z['history'])==str(z['state_sha']) and real.fingerprint(z['mit'])==str(z['mit_sha']),'trace')
    if marker:
        out['首动']+=edges(k,p,r,a,z,int(marker['start_ns']),int(marker['stop_ns']),tx)
    out['来源'].append(dict(clip=k,arm=p,roll_deg=TRIALS[p],moment_Nm=float(z['moment']),weight_N=float(z['weight']),
        steps=len(tx),contacts=len(z['ij']),residual_Nm=float(z['residual']),old_match=int(ref is not None),
        start_ns=t[0],previous_ns=z['previous'],state_sha=z['state_sha'],mit_sha=z['mit_sha'],sensor_sha=z['sensor_sha'],
        se2_sha=z['se2_sha'],load_sha=z['load_sha'],reaction_sha=real.fingerprint(z['ij'],z['vals'],z['torque']),
        command_sha=real.fingerprint(r['cmd_t'],r['cmd'])))
    v=lat.turn_score.score.aligned(r,dict(t=t,x=z['history'][::40],axes=a['names'],tick=z['tick'],mit=z['mit']))
    for label,sel in phases(tx,k,r,marker):
        sel &= tx<=t[-1]
        frames=sel[::40].copy()
        frames[0]=False
        err=(v['sim']-v['actual'])[frames]
        info=dict(clip=k,arm=p,phase=label,steps=sel.sum(),frames=frames.sum())
        row=dict(**info,wheel=real.rms(err[:,12:]),leg=real.rms(err[:,:12]),
                 gyro=real.rms(v['gyro'][frames]),tilt_deg=real.rms(v['tilt'][frames]),yaw_deg=real.rms(v['yaw'][frames]))
        if ref and label=='whole':require(abs(row['wheel']-float(ref['wheel_rmse']))<1.e-12,'turn score')
        if ref and k in LATERAL and label!='idle':
            saved,=[e for e in real.load_rows(oldfile(k,p,'时段')) if e['clip']==k and e['arm']==p and e['window']==label]
            require(abs(row['wheel']-float(saved['wheel']))<1.e-12,'lateral score')
        rows=[dict(**info,wheel=wheel,gap_mm=z['gaps'][j]*1000,speed_rmse=real.rms(err[:,12+j]),
             **forces(z,j,sel)) for j,wheel in enumerate(WHEELS)]
        out['逐轮']+=rows
        sums=np.array([x['normal_N'] for x in rows])
        out['时段'].append(dict(**row,left_N=sums[::2].sum(),right_N=sums[1::2].sum(),
            left_fraction=sums[::2].sum()/sums.sum(),normal_N=sums.sum(),
            friction_J=sum(x['friction_J'] for x in rows)))

def main(raw,dest):
    inputs=roll.prepare()
    out={k:[] for k in ('来源','首动','时段','逐轮')}
    for k,p in BATCH:
        with np.load(raw/(k+p+'.npz')) as z:analyze(k,p,dict(z),inputs,out)
    dest.mkdir()
    for name,rows in out.items():real.table(dest/(name+'.csv'),rows)
    real.save(dest/'摘要.json',dict(prior=PIN,mujoco=mj.__version__,urdf=real.SHA,plan=sha(BASE/'plan.md'),
        source={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('load*.py'))},
        device=False,independent=False,steps=sum(r['steps'] for r in out['来源']),
        contacts=sum(r['contacts'] for r in out['来源']),max_torque_error=max(r['residual_Nm'] for r in out['来源']),
        records={k:len(v) for k,v in out.items()}))
    print('MATCH load',len(out['来源']),len(out['逐轮']))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
