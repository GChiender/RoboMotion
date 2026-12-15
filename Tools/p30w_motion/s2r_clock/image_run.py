"""D1 optical/gyro clock fit and frozen D2 validation. The previous optical-only selection is immutable."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from s2r_initial.optic import batches,offline,table,f
from s2r_initial.optic_lock import read
from s2r_initial.optic_score import validate as visual_lock,LOCK
from .image import MS,GRID,EDGES,Gyro,predictions,arg,group,regions

C=f.CAMS
PRIOR=f.LAB/'P30W_仿真训练'/f.TAG/'视觉/转向回环01'
IMU=f.RAW/'主操作段_原频率.npz'
SCRIPT=Path(__file__).resolve()
PLAN=SCRIPT.parents[3]/'unit_tests/task_p30w_s2r_clock/image/plan.md'


def seal(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate(data,h):
    if seal(data)!=h:raise ValueError('invalid selection digest')


def rmse(x):return float(np.sqrt(np.mean(x*x)))


def index(ms):return int(ms)-int(GRID[0])


def assess(y,x,locked):
    losses=(y-x)**2
    curve=np.sqrt(losses.mean(axis=1))
    best=arg(losses)
    near=GRID[curve<=1.05*curve.min()+1.e-12]
    return dict(locked_ms=locked,zero_rmse_deg=curve[index(0)],locked_rmse_deg=curve[index(locked)],
                zero_mae_deg=np.mean(abs(y[index(0)]-x)),locked_mae_deg=np.mean(abs(y[index(locked)]-x)),
                profile_min_ms=best,profile_min_deg=min(curve),profile_105_lo=int(near[0]),
                profile_105_hi=int(near[-1]),profile_105_count=len(near),
                plus100_deg=curve[index(100)],minus100_deg=curve[index(-100)],
                lift=curve[index(0)]-curve[index(locked)],worse_frames=int((losses[index(0)]<losses[index(locked)]).sum()))


def direct(x,dx,u,du,edge):
    """Only the two optical traces. Shift x timestamps on the u trace; compare frame increments."""
    ref=np.r_[0.,np.cumsum(du)]
    def at(t):
        if np.any(t<u[0]) or np.any(t>u[-1]):raise ValueError('direct boundary')
        return np.interp(t-u[0],u-u[0],ref)
    g=GRID[:,None]*MS
    pred=at(x[1:][edge]+g)-at(x[:-1][edge]+g)
    loss=(pred-dx[edge])**2
    return arg(loss),np.sqrt(loss.mean(axis=1))


def source():
    visual_lock(PRIOR)
    if f.digest(IMU)!=f.NPZ:raise ValueError('source')
    return dict(code={p.name:f.digest(p) for p in [SCRIPT,SCRIPT.with_name('image.py'),PLAN]},
                optical=LOCK,gyro=f.NPZ,grid_ms=[-150,150,1],edge_radius=7,padding=12)


def inputs(stage):
    windows=read(PRIOR/'纯视觉长转.csv')
    pairs,spec=batches()
    if spec!=json.loads((PRIOR/'片源.json').read_text()):raise ValueError('capture identity')
    # Do not pass the other split to any fit or score function.
    base=0 if stage=='D1' else 2
    channels={}
    for j,c in enumerate(C):
        win=[v for v in windows if v['camera']==c and int(v['event']) in (1+base,2+base)]
        edges=[int(r[k]) for r in win for k in ('first','last')]
        if len(edges)!=4 or edges!=sorted(set(edges)):raise ValueError('visual events')
        start,end=edges[0]-12,edges[-1]+12
        seq=np.arange(start,end+1)
        rows=read(PRIOR/(c+'.csv'))[start:end+1]
        hz=np.array([int(r['board_ns']) for r in rows],np.int64)
        frames=[pairs[i][j] for i in seq]
        for v,r in zip(frames,rows,strict=True):
            if (v['sequence']!=int(r['sequence']) or v['board_ns']!=int(r['board_ns'])
                    or int(r['n'])<3 or r['fault'] or v['faults']):raise ValueError('unusable frame')
        if not (np.all(np.diff(hz)>0) and np.max(np.diff(hz))<=120*MS):raise ValueError('capture gap')
        scale=float(win[0]['px_per_turn'])
        if any(float(r['px_per_turn'])!=scale for r in win):raise ValueError('scale changed')
        labels=[group(i,edges) for i in seq[1:]]
        dx=np.array([float(r['dx']) for r in rows[1:]])
        channels[c]=dict(t=hz,seq=seq[1:],x=dx*360/scale,scale=scale,labels=labels,
                n=np.array([int(r['n']) for r in rows[1:]]),mask=regions(labels),dx=dx,
                dequeue=np.array([v['dequeue_ns'] for v in frames]),host=np.array([v['host_rx_mono_ns'] for v in frames]),
                uncertainty=np.array([v['delta_ns'] for v in frames]))
    if not np.array_equal(channels[C[0]]['seq'],channels[C[1]]['seq']):raise ValueError('not paired')
    lo=min(obj['t'][0] for obj in channels.values())-160*MS
    hi=max(obj['t'][-1] for obj in channels.values())+160*MS
    with np.load(IMU) as z:
        if z['imu_fields'][5]!='wz':raise ValueError('gyro field')
        all_t=z['imu_board_ns']
        i=np.searchsorted(all_t,lo)-1
        j=np.searchsorted(all_t,hi,side='right')+1
        if i<0 or j>len(all_t):raise ValueError('IMU unavailable')
        t=all_t[i:j]
        vals=np.degrees(z['imu'][i:j,5])
        for c,d in channels.items():
            which=np.searchsorted(z[c+'_sequence'],d['seq'])
            if not np.array_equal(z[c+'_board_ns'][which],d['t'][1:]):raise ValueError('image index mismatch')
    gyro=Gyro(t,vals)
    for d in channels.values():
        raw=d['t']
        d['p']=predictions(gyro,raw[:-1],raw[1:])
    return channels,gyro,dict(gyro_begin_ns=int(t[0]),gyro_end_ns=int(t[-1]),first_gyro=int(i),
                 last_gyro=int(j-1),max_gyro_gap_ns=int(np.diff(t).max()),count=len(t))


def fallback(s):
    if s is None or abs(s)==150:raise ValueError('no interior fit')
    return s


def fit(ch):
    per={}
    losses=[]
    for cam,d in ch.items():
        mask=d['mask']['edge']
        err=(d['p'][:,mask]-d['x'][mask])**2
        per[cam]=fallback(arg(err))
        losses.append(err)
    per['common']=fallback(arg(np.concatenate(losses,axis=1)))
    return per


def evaluate(ch,gyro,fixed,path):
    summaries=[];frames=[];curves=[];perturb=[];dual=[]
    for cam,d in ch.items():
        opt=fixed[cam]
        y,x=d['p'],d['x']
        t=d['t']
        a,b=t[:-1],t[1:]
        raw=d['dequeue']+t
        midpoint=gyro.at(a+(b-a)//2,'rate')*(b-a)*1e-9
        end=gyro.at(b,'rate')*(b-a)*1e-9
        deq=gyro.integrate(raw[:-1],raw[1:])
        for k,i in enumerate(d['seq']):
            frames.append(dict(camera=cam,seq=i,region=d['labels'][k],start_ns=a[k],end_ns=b[k],
                dequeue_ms=d['dequeue'][k+1]/1e6,host_rx_mono_ns=d['host'][k+1],
                offset_uncertainty_ns=d['uncertainty'][k+1],dx=d['dx'][k],blocks=d['n'][k],visual_deg=x[k],
                zero_deg=y[index(0),k],shift_ms=opt,locked_deg=y[index(opt),k],
                error_zero_deg=y[index(0),k]-x[k],error_locked_deg=y[index(opt),k]-x[k],
                midpoint_deg=midpoint[k],end_deg=end[k],dequeue_deg=deq[k]))
        for label,m in d['mask'].items():
            pred=y[:,m]
            obs=x[m]
            key=dict(camera=cam,region=label,n=len(obs))
            scan=assess(pred,obs,opt)
            summaries.append(dict(**key,**scan,common_ms=fixed['common'],
                common_deg=rmse(pred[index(fixed['common'])]-obs),end_deg=rmse(end[m]-obs),
                mid_deg=rmse(midpoint[m]-obs),dequeue_deg=rmse(deq[m]-obs),
                reversed_deg=rmse(pred[index(opt)]+obs),
                max_locked_deg=max(abs(pred[index(opt)]-obs))))
            err=pred-obs
            for dt,r in zip(GRID,err):
                curves.append(dict(**key,dt_ms=dt,rmse_deg=rmse(r),mae_deg=np.mean(abs(r))))
        m=d['mask']['edge']
        for what in ('all','low_scale','high_scale','L1',*EDGES):
            ok=m&~d['mask'][what] if what in EDGES else m
            ratio={'low_scale':.99,'high_scale':1.01}.get(what,1.)
            err=y[:,ok]-ratio*x[ok]
            curve=abs(err).mean(1) if what=='L1' else np.sqrt((err**2).mean(1))
            perturb.append(dict(camera=cam,condition=what,n=int(ok.sum()),profile_min_ms=GRID[curve.argmin()],
                            value_min_deg=curve.min(),zero_deg=curve[index(0)],locked_deg=curve[index(opt)]))
    u,v=[ch[k] for k in C]
    for c,z in ((u,v),(v,u)):
        name=C[0] if c is u else C[1]
        other=C[1] if c is u else C[0]
        for label in ('edge',*EDGES):
            best,line=direct(c['t'],c['x'],z['t'],z['x'],c['mask'][label])
            diff=fixed[name]-fixed[other]
            dual.append(dict(camera=name,other=other,region=label,profile_min_ms=best,
                        min_deg=line.min(),zero_deg=line[index(0)],locked_ms=diff,locked_deg=line[index(diff)]))
    for title,rows in [('逐帧',frames),('分窗',summaries),('曲线',curves),('扰动',perturb),('双摄',dual)]:
        table(path/(title+'.csv'),rows)
    delta=(u['t']-v['t'])/MS
    delivery=(u['host']-v['host'])/MS
    edge={r['camera']:r for r in summaries if r['region']=='edge'}
    accept=all(r['lift']>0 for r in summaries if r['region'] in ('edge',*EDGES))
    def quant(a):return list(np.percentile(a,[0,50,100]))
    meta=dict(fixed=fixed,first_seq=int(u['seq'][0]-1),last_seq=int(u['seq'][-1]),
              image_stamp_diff_ms=quant(delta),receive_diff_ms=quant(delivery),
              effective_stamp_diff_ms=quant(delta+fixed[C[0]]-fixed[C[1]]),
              frame_gap_ms=quant(np.r_[np.diff(u['t']),np.diff(v['t'])]/MS),
              dequeue_ms={k:quant(d['dequeue']/MS) for k,d in ch.items()},
              optical_turn_px={k:d['scale'] for k,d in ch.items()},improved_every_edge=bool(accept))
    print('summary',meta)
    for cam,r in edge.items():
        print(cam,{k:r[k] for k in ('n','zero_rmse_deg','locked_rmse_deg','profile_min_ms','common_deg')})
    print('direct',[(r['camera'],r['profile_min_ms']) for r in dual if r['region']=='edge'])
    return meta


def main(out,stage):
    if stage not in ('D1','D2'):raise ValueError('split')
    spec=source()
    if stage=='D1':
        out.mkdir()
    else:
        lock=json.loads((out/'D1冻结.json').read_text())
        validate(lock['data'],lock['sha256'])
        if lock['data']['source']!=spec:raise ValueError('source drift')
        for name,h in lock['data']['tables'].items():
            if f.digest(out/'D1'/name)!=h:raise ValueError('D1 table')
    ch,g,info=inputs(stage)
    if stage=='D1':fixed=fit(ch)
    else:
        if info['gyro_begin_ns']<=lock['data']['selection']['gyro_end_ns']:raise ValueError('leakage')
        fixed=lock['data']['fixed']
    folder=out/stage
    folder.mkdir()
    meta=evaluate(ch,g,fixed,folder)
    (folder/'摘要.json').write_text(json.dumps(dict(**meta,**info),indent=2))
    if stage=='D1':
        data=dict(source=spec,fixed=fixed,selection=info,tables={p.name:f.digest(p) for p in folder.iterdir()})
        print('D1 LOCK',seal(data))
        with (out/'D1冻结.json').open('x') as fp:json.dump(dict(data=data,sha256=seal(data)),fp,indent=2,ensure_ascii=False)
    else:print('held D1',lock['sha256'])


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]),sys.argv[2])
