"""Per-axis and per-action statistics on the native capture clocks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from statistics import mean,median
import csv,json,sys
import numpy as np
from .recording import records,extract,src,sha,real,MS,require
from .steps import compare
from .plant import process,sim,STEP,WHEELS
from s2r_prefix import score
from s2r_station.lateral_math import held

def paired(events,suffix='_ms'):
    return [r for r in events if all(r[p+suffix]!=None for p in ('real','base','delay'))]

def stats(events):
    common=paired(events)
    row=dict(events=len(events),paired=len(common),null_hits=sum(x['null'] for x in events),
             early_hits=sum(x['early'] for x in events))
    for p in ('real','base','delay'):
        vals=[q[p+'_ms'] for q in events if q[p+'_ms'] is not None]
        row[p+'_hits']=len(vals)
        row[p+'_p50_ms']=median(vals) if vals else None
        if p=='real':continue
        row[p+'_mae_ms']=mean(abs(q[p+'_diff']) for q in common) if common else None
        screen=Counter(q[p+'_screen'] for q in common)
        row.update({p+'_'+v:screen[v] for v in ('within','uncertain','outside')})
        alt=[q[p+'_contrast_ms'] for q in events if q[p+'_contrast_ms'] is not None]
        row[p+'_contrast_p50']=median(alt) if alt else None
        row[p+'_contrast_hits']=len(alt)
    return row

def sensitivity(events):
    out=[]
    for su,threshold in [('_s25',.025),('_ms',.05),('_s100',.1)]:
        group=paired(events,su)
        rec=dict(threshold=threshold,paired=len(group))
        for p in ('base','delay'):
            rec[p+'_mae_ms']=mean(abs(q[p+su]-q['real'+su]) for q in group) if group else None
        out.append(rec)
    return out

def worker(case):
    edge,nodes,tag,r,a,z=process(case)
    key,on,off,_,_,perm,_,_=case
    grid=a['t'][0]+np.arange(len(z['history']))*STEP
    for e in edge:
        e.update(stats([q for q in nodes if q['axis']==e['axis']]))
    jt,it=r['send_ns'],r['raw_imu_send_ns']
    sel=(jt>=on)&(jt<off+200*MS)
    imu=(it>=on)&(it<off+200*MS)
    y=r['raw_imu'][imu]
    truth=r['pose'][sel][:,perm]
    states=held(grid,z['history'],jt[sel],STEP)
    diff=np.c_[states[:,10:22],states[:,38:]]-truth
    est=held(grid,z['history'],it[imu],STEP)
    g=est[:,7:10]-y[:,3:6]
    quat=est[:,[4,5,6,3]]
    tilt=score.old.inclination(y[:,6:10],quat)
    yaw=score.yaw(quat)-score.yaw(y[:,6:10])
    yaw=np.degrees(yaw-yaw[0])
    detail=[]
    for j,name in enumerate(list(a['names'])+['gx','gy','gz']):
        x=diff[:,j] if j<16 else g[:,j-16]
        detail.append(dict(clip=key,axis=name,unit='rad' if j<12 else 'rad/s',samples=len(x),
                           rmse=real.rms(x),peak=float(max(abs(x))),bias=float(x.mean())))
    tag.update(score_end_ns=off+200*MS,leg_rmse=real.rms(diff[:,:12]),wheel_rmse=real.rms(diff[:,12:]),
       gyro_rmse=real.rms(g),tilt_rmse_deg=real.rms(tilt),tilt_peak_deg=max(abs(tilt)),
       yaw_rmse_deg=real.rms(yaw),yaw_end_deg=yaw[-1],**{k:v for k,v in stats(nodes).items() if k!='events'})
    np.testing.assert_allclose([x['free_rmse'] for x in edge],[x['rmse'] for x in detail[12:16]],rtol=0,atol=1.e-12)
    return edge,nodes,tag,detail

def output(folder,name,rows):
    with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(folder,workers):
    require(1<=workers<=8,'workers')
    jobs,source=records()
    cases=[extract(*j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:done=list(pool.map(worker,cases))
    edges=[r for x,_,_,_ in done for r in x]
    events=[r for _,x,_,_ in done for r in x]
    axes=[r for _,_,_,x in done for r in x]
    clips=[x for _,_,x,_ in done]
    require(len(set((x['clip'],x['axis'],x['event_ns']) for x in events))==len(events),'duplicates')
    summary=dict(clips=len(clips),axes=len(edges),windows=sum(c['windows'] for c in clips),**stats(events),
        urdf=sha(src.URDF),sources=source,session='C',independent=False,device_control=False)
    for k in ['real','sim']:
        summary[k+'_phase']=dict(Counter(r[k+'_phase'] for r in edges))
    folder.mkdir(parents=True,exist_ok=False)
    for name,rows in [('轴表',edges),('阶跃',events),('动作',clips),('自由轨迹',axes),('阈值',sensitivity(events))]:
        output(folder,name,rows)
    (folder/'汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in summary.items() if k!='sources'})
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
