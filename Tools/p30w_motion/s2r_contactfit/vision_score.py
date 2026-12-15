"""Post hoc comparisons. Estimates are immutable. No reference comes into Observer."""
from pathlib import Path
import sys,json
import numpy as np
from s2r_horizon.optic_leg import solve,geometry,signals
from .vision_run import old,f,table,read,require,dump,code,verify,PRIOR,MS,offline


def quiet(clock,rate,i):
    if i<0:return None
    a=int(clock[i])-500*MS
    j=clock.searchsorted(a,'right')-1
    if j<0:return None
    return int(np.max(np.abs(rate[j:i+1]))<=.05)


def spans(clock,rate,start,end):
    armed=False
    begin=None
    notes=[]
    for k in range(clock.searchsorted(start),clock.searchsorted(end,'right')):
        speed=abs(rate[k])
        if speed>.14 and not armed:
            armed=True
            begin=int(clock[k])
        if armed and quiet(clock,rate,k):
            notes.append((begin,int(clock[k])))
            armed=False
    if armed:notes.append((begin,None))
    return notes


def pairangle(fn,start,end):
    try:return np.asarray([fn(q)-fn(p) for p,q in zip(start,end)])
    except ValueError:return None


def board(r):return np.array([int(r['t0']),int(r['t2'])],dtype=np.int64)


def score(root,batch,mode):
    dest=root/batch/mode
    folder=root/batch
    track=read(dest/'轨迹.csv')
    index={int(r['seq']):r for r in track}
    frames=read(folder/'来源.csv')
    refs=old.references(PRIOR,True)[0][batch]
    t,q,*_=signals(batch)['real']
    geom=geometry()
    kin={};carry=0.
    with np.load(f.RAW/'主操作段_原频率.npz') as z:
        ti=z['imu_board_ns'];host=z['imu_host_mono_ns'];wz=z['imu'][:,5]
    require(np.all(np.diff(host)>0) and np.max(np.diff(ti))<6*MS,'imu gaps')
    segs=spans(ti,wz,min(board(track[0])),max(board(track[-1])))
    out=[];runtime=[];complete=0
    for i,(r,lat) in enumerate(zip(track,read(dest/'耗时.csv'),strict=True)):
        end=board(r)
        num=int(r['seq'])
        rx=int(r['rx'])
        pred=host.searchsorted(rx,'right')-1
        require(pred>=0 and ti[pred]>=max(end),'imu not yet received')
        coverage=pred<len(ti)-1 and rx-host[pred]<=20*MS
        received=int(ti[pred]) if coverage else None
        latest=ti.searchsorted(max(end),'right')-1
        cal=quiet(ti,wz,latest)
        now=quiet(ti,wz,pred) if coverage else None
        stamp=min(int(x['stamp'])-int(x['uncertainty']) for x in frames[2*i:2*i+2])
        require(rx>=stamp and num==int(lat['seq']),'clock')
        complete=max(complete,rx)+int(lat['total_ns'])
        runtime.append(dict(seq=num,rx=rx,stamp=stamp,ready=complete,lane_age_ms=(complete-stamp)/MS,
            work_ms=int(lat['total_ns'])/MS,serial_queue_ms=(complete-rx-int(lat['total_ns']))/MS,
            over250=int(complete-stamp>250*MS)))
        state=dict(seq=num,board=int(end.max()),rx=rx,frame_age_ms=(rx-stamp)/MS,
           pred=int(pred),last_imu=received,imu_lag_ms=(received-end.mean())/MS if coverage else None,
           origin=r['origin'],observed=int(r['state']=='observed'),consistent=r['consistent'],
           low=int(r['low']),held=int(r['held']),quiet_frame=cal,quiet_rx=now,
           vision_rate=r['speed'],vision=r['heading'],raw=r['accum'],fix=r['fix'])
        for name in ['imu','wz','sr9','leg']:
            state[name+'_rate']=None
            state[name]=None
        state.update(imu_now=None,forecast=None,hold_age_ms=None,hold_rx_ms=None)
        if i:
            start=board(track[i-1])
            dt=(end-start)*1e-9
            leg=np.asarray([solve(t,q,geom,int(a),int(b))['yaw'] for a,b in zip(start,end)])
            state['leg_rate']=float(np.mean(leg/dt))
            carry+=float(leg.mean())
            for k in ('imu','wz','sr9'):
                aa=pairangle(refs[k],start,end)
                if aa is not None:state[k+'_rate']=float(np.mean(aa/dt))
            if r['origin']:
                seq=int(r['origin']);initial=board(index[seq])
                for k in ('imu','wz','sr9'):
                    aa=pairangle(refs[k],initial,end)
                    if aa is not None:state[k]=float(aa.mean())
                state['leg']=carry-kin[seq]
                if coverage:
                    state['imu_now']=float(pairangle(refs['imu'],initial,[received]*2).mean())
                    state['forecast']=float(r['heading'])+float(r['speed'])*state['imu_lag_ms']*.001
                if state['held']:
                    # Match to latest already-started IMU episode. Negative values denote an early hold.
                    matches=[y for x,y in segs if int(initial.min())-200*MS<=x<=int(end.max())]
                    if matches and matches[-1] is not None:
                        state['hold_age_ms']=(int(end.max())-matches[-1])/MS
                        if coverage:state['hold_rx_ms']=(received-matches[-1])/MS
        kin[num]=carry
        out.append(state)
    events=[]
    for x,y in segs:
        ix=None if y is None else int(ti.searchsorted(y))
        events.append(dict(start=x,quiet=y,rx_quiet=None if ix is None else int(host[ix])))
    table(dest/'评分.csv',out)
    table(dest/'时间.csv',runtime)
    table(dest/'惯导低速.csv',events)
    stats=[]
    for x,y in [('vision_rate','imu_rate'),('vision_rate','wz_rate'),('vision_rate','leg_rate'),
                ('vision_rate','sr9_rate'),('raw','imu'),('vision','imu'),('vision','leg'),
                ('vision','sr9'),('vision','imu_now'),('forecast','imu_now')]:
        for group,ok in [('all',lambda r:True),('turn',lambda r:abs(r['imu_rate'] or 0)>=40),
                         ('edge',lambda r:abs(r['imu_rate'] or 0)<40),('consistent',lambda r:int(r['consistent']))]:
            valid=[r for r in out if ok(r) and r[x] not in ('',None) and r[y] not in ('',None)]
            if not valid:continue
            err=np.array([float(r[x])-float(r[y]) for r in valid])
            stats.append(dict(x=x,y=y,group=group,n=len(valid),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),
              p95=np.percentile(abs(err),95),peak=abs(err).max(),worst=valid[int(np.argmax(abs(err)))]['seq']))
    table(dest/'指标.csv',stats)
    print(batch,mode,events)
    for r in out:
        if r['held']:print('held',*[r[z] for z in ('seq','origin','vision','raw','imu','leg','sr9','hold_age_ms','hold_rx_ms')])
    for r in stats:
        if r['group']=='all':print(r['x'],r['y'],r['n'],round(r['mae'],3),round(r['rmse'],3),round(r['peak'],3))


def main(root,batch):
    if batch=='D2':verify(root)
    for mode in ('','轻量'):score(root,batch,mode)
    if batch=='D1':
        folder=root/'D1'
        dump(root/'冻结.json',dict(code=code(),visual=old.LOCK,scale=json.loads((folder/'scale.json').read_text()),
            files={str(x.relative_to(folder)):f.digest(x) for x in sorted(folder.rglob('*')) if x.is_file()}))
    else:
        src=[{r['sha256'] for r in read(root/k/'来源.csv')} for k in ('D1','D2')]
        require(src[0].isdisjoint(src[1]),'repeated frames')


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]),sys.argv[2])
