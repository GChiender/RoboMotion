"""Causal gyro transport and retrospective, image-only hold-out tests. Does not authorize movement."""
import sqlite3,datetime,platform
from .optic_atlas import *
from .optic_math import blend,wrap,available
from s2r_clock.image import Gyro,group,EDGES

H=100_000_000
BOUND={'D1':(4572,4676,4679,4784),'D2':(4815,4917,4931,5031)}
def unwrap(x):return np.degrees(np.unwrap(np.radians(x)))
def scores(rows,key):
    v=np.array([r[key] for r in rows],float)
    return dict(n=len(v),rmse=np.sqrt(np.mean(v*v)),mean_abs=np.mean(abs(v)),p95=np.percentile(abs(v),95),
                peak=max(abs(v)),bias=np.mean(v))
def mode(x):return 'edge' if x in EDGES else 'body' if 'body' in x else 'other'

def compare(s,out,g):
    sql=s/'时间对齐/逐帧IMU.sqlite3'
    versions=json.loads(signed(out.parent/'图像交付核对01','版本.json').read_text())
    need(digest(sql)==versions['sources']['同步影像/时间对齐/逐帧IMU.sqlite3'],'gyro evidence')
    db=sqlite3.connect(sql.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    data=read(out/(g+'视觉.csv'))
    lo,hi=RANGE[g]
    begin=min(int(r['board_ns']) for r in data)-20_000_000
    end=max(int(r['board_ns']) for r in data)+20_000_000
    pkt=list(db.execute('SELECT id,send_ns,host_rx_mono_ns,wz,qx,qy,qz,qw FROM imu WHERE send_ns BETWEEN ? AND ? ORDER BY send_ns',(begin,end)))
    idx,ts,hs,wz,qx,qy,qz,qw=map(np.asarray,zip(*pkt))
    need(min(np.diff(hs))>=0 and np.all(np.diff(idx)==1),'gyro order')
    gyro=Gyro(ts,np.degrees(wz))
    yaw=unwrap(np.degrees(np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))))
    ref=lambda t:np.interp(t-ts[0],ts-ts[0],yaw)
    gaps=1+np.flatnonzero(np.diff(hs)>20_000_000)
    curves=[];tests=[];groups=[];targets={}
    cols=lambda cam,k,d=float:np.asarray([d(r[k]) for r in data if r['camera']==cam])
    seq=np.arange(lo,hi+1)
    clock=[cols(c,'board_ns',int) for c in CAMS]
    arrival=[cols(c,'host_ns',int) for c in CAMS]
    phases=[unwrap(cols(c,'phase')) for c in CAMS]
    admitted=(cols(CAMS[0],'support',int)*cols(CAMS[1],'support',int)>0)&(abs(wrap(phases[0]-phases[1]))<=5.)
    ok=np.minimum.accumulate(admitted.astype(int))
    # Per-lens t+100 ms projection. Prediction accesses only its own current and prior frame and arrived gyro.
    # Future images are read solely by the scoring operation.
    for c,cam in enumerate(CAMS):
        t=clock[c];h=arrival[c];phase=phases[c]
        need(np.array_equal(cols(cam,'seq',int),seq),'window')
        flow=cols(cam,'flow')
        w=gyro.at(t);q=ref(t)
        targets[cam]=dict(atlas=phase-phase[0],flow=flow,gyro=w-w[0],attitude=q-q[0])
        for i in range(1,len(t)-1):
            a=t[i];target=a+H
            if target>t[-1]:continue
            k=available(ts,hs,h[i],target)
            # Only the retrospective score uses b (the future image index).
            b=int(np.searchsorted(t,target))
            need(h[i+1]>h[i] and t[b]>=target and b>i,'future image')
            alpha=(target-t[b-1])/(t[b]-t[b-1])
            increment=wrap(blend(phase[b-1],phase[b],alpha)-phase[i])
            local_flow=flow[b-1]*(1-alpha)+flow[b]*alpha-flow[i]
            rate=wrap(phase[i]-phase[i-1])*H/(a-t[i-1])
            local_rate=(flow[i]-flow[i-1])*H/(a-t[i-1])
            k0=int(np.searchsorted(ts,a,side='right')-1)
            if k>=0:
                pred=gyro.at(target)-w[i]
                # Every source IMU sample used to transport this pose has reached the host by this JPEG.
                need(hs[k]<=h[i] and ts[k]>=target and hs[k0]<=h[i],'late gyro')
            else:pred=None
            intervals=group(int(seq[i]+1),BOUND[g])
            row=dict(cam=cam,seq=seq[i],section=intervals,mode=mode(intervals),t_ns=a,rx_ns=h[i],
                target_ns=target,first_holdout_rx_ns=h[i+1],score_right_seq=seq[b],alpha=alpha,
                available=int(k>=0),current_admitted=int(admitted[i]),
                usable=int(admitted[i-1:b+1].all()),gyro_start=idx[k0],gyro_end=idx[k] if k>=0 else None,
                last_gyro_lead_ns=h[i]-hs[k] if k>=0 else None,
                rx_gaps=int(sum(k0<e<=k for e in gaps)) if k>=0 else None,atlas_delta=increment,
                flow_delta=local_flow,unchanged=-increment,constant=wrap(rate-increment),
                optical=wrap(local_rate-increment),gyro_delta=pred,
                compensated=wrap(pred-increment) if pred is not None else None,
                reversed=wrap(-pred-increment) if pred is not None else None,
                local_unchanged=-local_flow,local_constant=local_rate-local_flow,
                local_compensated=pred-local_flow if pred is not None else None)
            tests.append(row)
    for i,j in enumerate(seq):
        need(clock[0][i]>clock[1][i],'view order')
        dt=float(gyro.at(clock[0][i])-gyro.at(clock[1][i]))
        k=available(ts,hs,max(arrival[0][i],arrival[1][i]),clock[0][i])
        need(k>=0,'no current gyro')
        diff=wrap(phases[0][i]-phases[1][i])
        vals={c+'_'+a:b[i] for c,m in targets.items() for a,b in m.items()}
        for a in ['atlas','flow','gyro','attitude']:
            vals['mean_'+a]=np.mean([p[a][i] for p in targets.values()])
        curves.append(dict(seq=j,admitted=int(admitted[i]),cross=diff,gyro_z=dt,
             cross_corrected=wrap(diff-dt),cross_wrong=wrap(diff+dt),
             transport_lead_ns=max(arrival[0][i],arrival[1][i])-hs[k],**vals))
    for label in ['all','usable']:
        for cam in (*CAMS,'both'):
            for kind in ['all','body','edge','other',*EDGES]:
                rows=[r for r in tests if r['available'] and cam in (r['cam'],'both')
                       and kind in ('all',r['mode'],r['section']) and (label=='all' or r['usable'] and r['rx_gaps']==0)]
                if not rows:continue
                for method in ('unchanged','constant','optical','compensated','reversed',
                               'local_unchanged','local_constant','local_compensated'):
                    groups.append(dict(label=label,camera=cam,part=kind,method=method,**scores(rows,method)))
    lengths=[]
    for c in ['video0','video2','mean']:
        for a in ('flow','atlas'):
            for refname in ('gyro','attitude'):
                aa=np.array([r[c+'_'+a] for r in curves]);rr=np.array([r[c+'_'+refname] for r in curves])
                lengths.append(dict(camera=c,method=a,ref=refname,end=aa[-1],end_error=aa[-1]-rr[-1],
                    max_step=max(abs(np.diff(aa))),**scores([{'e':x} for x in (aa-rr)[1:]],'e')))
    for suffix,obj in [('双侧',curves),('补偿',tests),('统计',groups),('累计',lengths)]:write(out/(g+suffix+'.csv'),obj)
    summary=dict(packets=[int(idx[0]),int(idx[-1])],observations=len(curves),admitted=int(admitted.sum()),
       max_interval=int(max(np.diff(ts))),pc_gaps=len(gaps),intervals=len(tests),
       available=sum(r['available'] for r in tests),late=sum(r['rx_gaps']!=0 for r in tests if r['available']),
       cross={m:scores(curves,m) for m in ('cross','cross_corrected','cross_wrong')})
    dump(out/(g+'概览.json'),summary)
    print(summary)
    for q in groups:
        if q['label']=='all' and q['camera']=='both' and q['part'] in ('all','edge','body'):
            print(q['part'],q['method'],q['n'],round(q['rmse'],4),round(q['peak'],4))

def frozen(out,plan):
    root=out.parent
    p=Path(__file__).parent
    code=list(p.glob('optic*.py'))+[p.parent/k for k in ['s2r_clock/image.py','s2r_initial/optic.py','s2r_async/clock_tools.py']]
    return dict(code={str(a.relative_to(p.parent)):digest(a) for a in code},
        plan=digest(plan),atlas=digest(out/'首圈模板.csv'),d1={x.name:digest(x) for x in sorted(out.glob('D1*'))},
        sources={k:digest(root/k/'SHA256SUMS') for k in ('图像交付核对01','转向回环01')},
        python=platform.python_version(),cv=cv2.__version__,numpy=np.__version__)

if __name__=='__main__':
    s,out,g,plan=sys.argv[1:];out=Path(out);plan=Path(plan)
    if g=='D1':
        compare(Path(s),out,g)
        dump(out/'冻结.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),proof=frozen(out,plan)))
    elif g=='D2':
        need(frozen(out,plan)==json.loads((out/'冻结.json').read_text())['proof'],'lock mismatch')
        compare(Path(s),out,g)
        need(json.loads((out/'D2概览.json').read_text())['packets'][0]>
             json.loads((out/'D1概览.json').read_text())['packets'][1],'overlap')
