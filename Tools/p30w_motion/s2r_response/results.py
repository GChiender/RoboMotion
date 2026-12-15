"""Score original board instants. Separate conditional replay from autonomous feedback."""
import sys
from pathlib import Path
import numpy as np
from . import local,sensor
from .context import load,HERE
from s2r_pivot import free
from s2r_pivot.free import DEV,CHECK,MS,sha,require
from s2r_prefix import score,turns
from s2r_sweep.clock_review import table

def short(src,out):
    c=load(src/'冻结.json')
    d=load(src/'已复核.json')
    require(sha(src/'冻结.json')==d['frozen'] and sha(src/'设计.json')==c['plan'] and
        load(src/'设计.json')['pins']==local.pins() and sha(src/'选择.csv')==c['score'],'local inputs')
    left=list(local.evaluate(src,DEV,c['c']))
    i,r=local.select(left)
    out.mkdir()
    table(out,'排序',r)
    require(i==c['choice'] and sha(out/'排序.csv')==c['score'],'local winner')
    rows=[];axes=[];initial=[]
    for meta,z,delta,tilt in left+list(local.evaluate(src,CHECK,d['d'])):
        if not meta['trial']:
            for k,t in enumerate(z['t']):
                initial.append(dict(series=meta['series'],idx=k,t_ns=t,mode=z['mode'][k],
                    state_age_ms=(t-z['jt'][k])/MS,imu_age_ms=(t-z['it'][k])/MS,z_m=z['init'][k,0],
                    gap_mm=1000*max(z['init'][k,1:5]),vxy=np.linalg.norm(z['init'][k,5:7]),vz=z['init'][k,7]))
        for j,ms in enumerate(local.H):
            for m in ('all','walk','stand','switch'):
                mask=z['mode']==m if m!='all' else np.ones(len(z['mode']),bool)
                if not mask.any():continue
                values=local.metrics(delta[mask,j],tilt[mask,j])
                rows.append(dict(**meta,ms=ms,mode=m,n=mask.sum(),**values))
            for b,name in enumerate([*z['axes'],'gyro_x','gyro_y','gyro_z']):
                y=delta[:,j,b]
                axes.append(dict(series=meta['series'],trial=meta['trial'],ms=ms,axis=name,n=len(y),
                    unit='rad' if b<12 else 'rad/s',rmse=np.sqrt(np.mean(y*y)),bias=y.mean(),peak=max(abs(y))))
    require(len(initial)==594 and len(axes)==10260,'short count')
    table(out,'初态',initial);table(out,'预测',rows);table(out,'逐轴',axes)
    print('short',len(initial),len(rows),len(axes))

def observe(src,out):
    require(load(src/'设计.json')==sensor.pins(src.parent),'sensor input')
    rows=[];axes=[];stops=[]
    for keys,group,prior in [(DEV,'C','设计'),(CHECK,'D','C')]:
        item=load(src/(group+'.json'))
        require(item['previous']==sha(src/(prior+'.json')),'inputs')
        for key,raw,args,events in free.source(keys):
            it,imu=raw['raw_imu_send_ns'],raw['raw_imu']
            for i in sensor.MODELS:
                for arm in sensor.ARMS:
                    f=src/f'{key}_{i:02d}_{arm}.npz'
                    h=sha(f)
                    require(item['files'][f.name]==h,'sensor trace')
                    with np.load(f) as file:z=dict(file)
                    sensor_log=z['sensor']
                    a=sensor.constants(arm)
                    diff=sensor_log[:,17:]-sensor_log[:,1:17]
                    require(np.array_equal(sensor_log[:,0]%20,np.full(len(sensor_log),3)) and
                            (diff[:,a==0]==0).all() and (diff[:,a!=0]!=0).any()==bool(a.any()),'velocity filter')
                    np.testing.assert_array_equal(z['t'],args['t'])
                    if arm=='raw':
                        with np.load(src.parent/'整段'/f'{key}_{i:02d}.npz') as ref:
                            for x in ref:np.testing.assert_array_equal(ref[x],z[x])
                    y=score.aligned(raw,z)
                    tag=dict(series=key,trial=i,arm=arm)
                    windows,b=score.by_time(z,y,tag)
                    total,=[r for r in windows if r['window']=='total']
                    axes.extend(r for r in b if r['window']=='total')
                    errors=[]
                    for event,t in events.items():
                        edges=t+MS*np.array([0,400])
                        use=slice(it.searchsorted(t)-1,it.searchsorted(edges[1])+1)
                        real=turns.angles(it[use],imu[use,6:10],edges)[0]
                        sim=turns.angles(z['t'],z['x'][:,[4,5,6,3]],edges)[0]
                        errors.append(abs(sim-real))
                        stops.append(dict(**tag,event=event,real=real,sim=sim,error=sim-real,abs_error=abs(sim-real)))
                    rows.append(dict(**total,stop=np.mean(errors),worst_stop=max(errors),input_delta=np.sqrt(np.mean(diff**2)),
                        source='速度/'+f.name,digest=h))
    out.mkdir()
    table(out,'轨迹',rows);table(out,'关节',axes);table(out,'切换',stops)
    print('sensor',len(rows),len(axes),len(stops))

if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    short(root/'短窗',dest/'局部')
    observe(root/'速度',dest/'读数')
