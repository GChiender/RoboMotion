"""Compare the held gain and baseline at the same board times. No per-trial alignment."""
from pathlib import Path
import sys
import numpy as np
from s2r_sweep.clock_review import table
from s2r_coasting.brake_score import rms
from . import rate_roll as r
from .rate_roll import DEV,CHECK,base,MS,require,load,sha,rate_fit,score

def evaluate(meta,raw,z,s,a,b):
    t=s['t']
    ix=(t>a)&(t<=b)
    ii=t[ix]
    ticks=z['tick']
    req=(ticks>=a)&(ticks<b)
    valid=req&(np.abs(s['offset'])<=1)
    if not ix.any() or not req.any():raise ValueError('window too short')
    sensor=s['sim']-s['actual']
    err=np.c_[sensor,s['gyro']][ix]
    axes=list(z['axes'])+['gyro_x','gyro_y','gyro_z']
    d=np.sqrt(np.mean(np.square(err),axis=0))
    anchor=float(np.interp(a-t[0],t-t[0],s['yaw']))
    q=z['shaped'][req,2]
    v=z['view'][req,2]
    key=raw['cmd_t'].searchsorted(ticks[req]-base.old.LAG*1000,'right')-1
    require(key.min()>=0 and max(ticks[req]-raw['cmd_t'][key])<52*MS,'unobserved command')
    cmd=raw['cmd'][key,2]
    ratings=r.rates(raw,z,a,b)
    tilt=s['tilt'][ix]
    m=s['mit'][valid]
    base_rate=float(q.mean())
    flags=np.r_[d[:12]<=.02,d[12:16]<=.15,d[16:]<=.05]
    common=dict(**meta,on_ns=int(a),off_ns=int(b),frames=len(ii))
    record=dict(**common,**ratings,input_low=cmd.min(),input_high=cmd.max(),input_avg=cmd.mean(),
        expected_low=q.min(),expected_high=q.max(),expected_avg=base_rate,
        view_avg=v.mean(),real_tracking=ratings['real_rate']-base_rate,
        sim_tracking=ratings['sim_rate']-base_rate,abs_deg=abs(ratings['error_deg']),
        leg=rms(d[:12]),wheel=rms(d[12:16]),gyro=rms(d[16:]),tilt=rms(tilt),tilt_peak=tilt.max(),
        leg_max=d[:12].max(),wheel_max=d[12:16].max(),gyro_max=d[16:].max(),
        leg_name=axes[d[:12].argmax()],wheel_name=axes[12+d[12:16].argmax()],
        gyro_name=axes[16+d[16:].argmax()],yaw_rmse=rms(s['yaw'][ix]-anchor),
        mit_leg=rms(m[:,:12,0]) if len(m) else None,mit_wheel=rms(m[:,12:,1]) if len(m) else None,
        mit_kept=len(m),mit_missing=int(req.sum())-len(m),all_axes=int(flags.all()),
        passed=int(flags.all() and rms(tilt)<=1 and max(tilt)<=3))
    axis_rows=[dict(**common,axis=axis,unit='rad' if j<12 else 'rad/s',rmse=d[j],
       peak=max(abs(err[:,j])),bias=err[:,j].mean(),passed=int(flags[j])) for j,axis in enumerate(axes)]
    return record,axis_rows

def audit(out):
    meta=load(out/'方案.json')
    locked=load(out/'冻结.json')
    manifest=load(out/'回执.json')
    require(meta['code']==r.pins() and manifest['freeze']==sha(out/'冻结.json') and
            locked['plan']==sha(out/'方案.json') and not meta['authorized'] and not meta['device'],'experiment identity')
    require(locked['gain']==rate_fit.coefficient(locked['observations']),'gain')
    tracks=manifest['trajectories']
    require(tracks[0]==locked['training'] and len(tracks)==14 and
        {(d['series'],d['branch'],d['mode']) for d in tracks}==
        {(k,b,mode) for k in ('D','D1',*DEV) for b in (['full','sr9'] if k=='D' else ['full'])
          for mode in ['base','fit']},'design')
    return tracks,locked

def sources():
    k,raw,args,_=next(base.read(CHECK))
    yield k,raw,args
    raw,args,_,_=r.chain.setup()
    yield 'D',raw,args
    for k,raw,args,_ in base.read(DEV):yield k,raw,args

def collect(src,dst):
    tracks,locked=audit(src)
    windows=[];axes=[];totals=[]
    for k,raw,args in sources():
        cuts=r.get_cuts(k,raw,args['t'])
        for item in [j for j in tracks if j['series']==k]:
            branch=item['branch'];mode=item['mode']
            meta=dict(series=k,branch=branch,mode=mode)
            f=src/r.name(k,branch,mode)
            require(f.name==item['source'] and sha(f)==item['digest'] and
                sha(r.reference(k,branch))==item['reference'],'source')
            with np.load(f) as data:z=dict(data)
            np.testing.assert_array_equal(z['t'],args['t'])
            np.testing.assert_array_equal(z['view'],rate_fit.scale(z['shaped'],locked['gain'] if mode=='fit' else 1.))
            if mode=='base' or k in DEV:
                with np.load(r.reference(k,branch)) as ref:
                    for field in ['x','mit','vxy','t','tick','switch','shaped']:
                        np.testing.assert_array_equal(z[field],ref[field])
            aligned=score.aligned(raw,z)
            record,ax=evaluate(dict(**meta,event=k,phase='total'),raw,z,aligned,*z['t'][[0,-1]])
            totals.append(record);axes.extend(ax)
            for j,(event,on,off,hold) in enumerate(cuts):
                for label,a,b in rate_fit.windows(on,off,hold):
                    row,ax=evaluate(dict(**meta,event=event,phase=label),raw,z,aligned,a,b)
                    row['switch_skew_ms']=(z['switch'][j]-hold)/MS
                    if k=='D1' and mode=='base' and label=='core':
                        check=locked['observations'][j]
                        require(all(check[c]==row[c] for c in ['event','real_rate','sim_rate','bias']),'fit source')
                    windows.append(row);axes.extend(ax)
    for name,rows,n in [('轨迹',tracks,14),('分窗',windows,140),('汇总',totals,14),('逐轴',axes,2926)]:
        require(len(rows)==n,'missing '+name)
        table(dst,name,rows)
    for row in windows:
        if row['series']=='D' and row['phase']=='core':
            print(row['branch'],row['mode'],row['event'],*[round(row[k],6) for k in
              ['expected_low','expected_high','real_rate','sim_rate','error_deg','wheel_max']])

if __name__=='__main__':collect(*map(Path,sys.argv[1:]))
