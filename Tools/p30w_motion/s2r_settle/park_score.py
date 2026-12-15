"""Audit replay links and terminal hold, with no truth input into dispatch."""
import csv, io, json, sys, hashlib
import numpy as np
from pathlib import Path
from .park import jobs, sha, need, N, COLS, GRAPH, WHEELS, SOURCE, TRIALS, MAP, offline


def stop25(s):
    valid=(np.hypot(s[:,7],s[:,8])<=.01)&(np.abs(s[:,12])<=.05)
    return np.r_[np.zeros(24,bool),np.lib.stride_tricks.sliding_window_view(valid,25).all(axis=1)]


def angles(s):
    w,x,y,z=s[:,3:7].T
    return np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))


def breaks(flags):
    i=np.flatnonzero(flags)
    if not len(i):return []
    edges=np.diff(np.r_[flags[i[0]:],True].astype(int))
    return list(zip(i[0]+1+np.flatnonzero(edges<0),i[0]+1+np.flatnonzero(edges>0)))


def review(g):
    return (g[:,[1,2,3,4,5,6,8]]==np.array([1,0,0,0,1,1,1])).all(axis=1)


def path(base,r):
    return base/'轨迹'/(r['file']+'_'+r['brake']+'.npz')


def score(base,r):
    file=path(base,r)
    old=SOURCE/r['brake']/r['file']/'trace.npz'
    with np.load(file) as a,np.load(old) as o:
        s,b,g,slip,load=[a[k] for k in ('state','channels','graph','slip','normal')]
        start=int(a['detected_ms'])
        cut=int(a['cut_ms'])
        need(a['source']==sha(old)==r['sha'] and a['review']==r['review']==sha(old.with_name('review.json')),'link')
        need(tuple(a['columns'])==COLS and tuple(a['events'])==GRAPH and tuple(a['wheels'])==WHEELS,'schema')
        need(start==int(r['detected_ms']) and cut==20*len(o['plant']),'clock')
        origin=start//20
        n=(cut-start)//20
        need(np.array_equal(s[:n+1],o['plant'][origin-1:,:13]),'state continuity')
        need(np.array_equal(b[:n,6],np.abs(o['command'][origin:]).max(axis=1).astype('f4')),'velocity continuity')
    need(s.shape==(N+n+1,13) and b.shape==(N+n,len(COLS)) and
         slip.shape==load.shape==(N+n,4),'length')
    need(all(np.isfinite(x).all() for x in (s,b,g,load)) and np.isfinite(slip[load>0]).all(),'numeric')
    planned=np.union1d([start],np.arange((start+199)//200*200,cut+30000,200))
    need(np.array_equal(planned,g[:,0]),'missing graph ticks')
    need(np.array_equal(g[:,7],b[(g[:,0]-start)//20,2]),'graph speed sample')
    need(np.all(b[:,3]==1) and np.all(b[:,1]==int(r['mode']=='pair_loss')),'fault not latched')
    speed=np.hypot(s[:,7],s[:,8])*1000.
    spin=np.abs(s[:,12])
    true=stop25(s)
    need(true[n] and int(np.argmax(true))*20==int(r['settle_ms']),'baseline stop timing')
    first=int(np.argmax(true))
    zero=int(np.argmax(b[:,6]<=1.e-10))
    need(20*zero==int(r['zero_ms']),'baseline ramp timing')
    yaw=angles(s)
    drift=np.linalg.norm(s[n:,:2]-s[n,:2],axis=1)*1000.
    heading=yaw[n:]-yaw[n]
    excursion=np.linalg.norm(s[:,:2]-s[0,:2],axis=1)*1000.
    need(abs(float(r['extent_mm'])-max(excursion[:n+1]))<1.e-7,'extent mismatch')
    # Revoke the window on one bad frame. Report physical exceedances separately.
    gaps=breaks(true)
    bad=(speed>10.)|(spin>.05)
    measured=b[:,2].astype(bool)
    ext_spd=speed[n:]
    ext_spin=spin[n:]
    wheel_slip=np.where(load[n:]>0,slip[n:],np.nan).astype(float)*1000.
    w,x,y,z=s[n:,3:7].T
    pitch=np.degrees(np.arcsin(np.clip(2.*(w*y-x*z),-1.,1.)))
    roll=np.degrees(np.arctan2(2.*(w*x+y*z),1.-2.*(x*x+y*y)))
    peak_wheel=np.unravel_index(np.nanargmax(wheel_slip),wheel_slip.shape)
    extension=g[:,0]>=cut
    need(extension.sum()==150,'30 s scheduler count')
    key=dict(id=r['id'],label=r['label'],model=r['model'],mode=r['mode'],brake=r['brake'])
    faults=[dict(**key,loss_from_fault_ms=int(a)*20,loss_ms=int(a-n)*20,recovered_ms=int(z-n)*20 if z<len(true) else '',
                 invalid_ms=int(z-a)*20,peak_mm_s=float(max(speed[a:z])),peak_rad_s=float(max(spin[a:z])),
                 exceed_samples=int(bad[a:z].sum())) for a,z in gaps]
    row=dict(**key,detected_ms=start,old_end_ms=cut,duration_ms=(len(s)-1)*20,
            scheduler_ticks=len(g),scheduler_after=int(extension.sum()),invalid_review=int((~review(g)).sum()),
            permits=int(g[:,2].sum()),enabled=int(b[:,4].sum()),nonzero_requests=int(np.count_nonzero(b[:,5])),
            residual_commands=int((b[:,6]>1.e-10).sum()),zero_ms=zero*20,reexcited=int((b[zero:,6]>1.e-10).sum()),
            first_stop_ms=first*20,lost=len(gaps),extension_lost=len(breaks(true[n:])),invalid_after=int((~true[n:]).sum()),
            final_still=int(true[-1]),final_stop_ms=(int(np.flatnonzero(~true)[-1])+1)*20 if true[-1] else '',
            last_exceed_ms=(int(np.flatnonzero(bad[n:])[-1])*20 if bad[n:].any() else ''),
            overspeed_after=int(bad[n:].sum()),max_mm_s=float(ext_spd.max()),max_rad_s=float(ext_spin.max()),
            observed_false_after=int((measured[n:]&~true[n:-1]).sum()),
            observed_miss_after=int((~measured[n:]&true[n:-1]).sum()),
            at_detection_peak_mm=float(excursion.max()),peak_after_first_stop_mm=float(1000*np.linalg.norm(s[first:,:2]-s[first,:2],axis=1).max()),
            shift_mm=float(drift.max()),shift_at_ms=int(drift.argmax()*20),final_shift_mm=float(drift[-1]),
            path_mm=float(np.linalg.norm(np.diff(s[n:,:2],axis=0),axis=1).sum()*1000),
            final_x_mm=float((s[-1,0]-s[n,0])*1000),final_y_mm=float((s[-1,1]-s[n,1])*1000),
            shift_5s_mm=float(drift[250]),shift_10s_mm=float(drift[500]),shift_20s_mm=float(drift[1000]),
            height_mm=float(np.abs(s[n:,2]-s[n,2]).max()*1000),heading_deg=float(np.abs(heading).max()),
            final_yaw_deg=float(heading[-1]),yaw_5s_deg=float(heading[250]),yaw_10s_deg=float(heading[500]),
            yaw_20s_deg=float(heading[1000]),yaw_at_ms=int(np.argmax(abs(heading)))*20,
            tail_yaw_deg=float(heading[-1]-heading[-501]),tail_walk_mm=float(1000*np.linalg.norm(s[-1,:2]-s[-501,:2])),
            pitch_deg=float(abs(pitch-pitch[0]).max()),roll_deg=float(abs(roll-roll[0]).max()),
            outside=int(drift.max()>80 or np.abs(heading).max()>5),
            peak_slip_mm_s=float(np.nanmax(wheel_slip)),slip_sum_mm=float(np.nansum(wheel_slip,axis=0).max()*.02),
            peak_slip_wheel=WHEELS[peak_wheel[1]],peak_slip_at_ms=float(peak_wheel[0])*20+19.5,
            min_normal_n=float(load[n:].min()),zero_load=int((load[n:]<=0).sum()),
            max_peak_nm=float(b[:,8].max()),peak_after_nm=float(b[n:,8].max()),over=int(b[:,9].sum()),
            over_after=int(b[n:,9].sum()),state_sha=hashlib.sha256(s.tobytes()).hexdigest(),prefix=r['sha'],file=str(file.relative_to(base)),sha=sha(file))
    row.update({wheel+'_peak_mm_s':float(np.nanmax(wheel_slip[:,j])) for j,wheel in enumerate(WHEELS)})
    return row,faults


def collect(base,partial=False):
    plan=json.loads((base/'设计.json').read_bytes())
    need(plan['code']==sha(Path(__file__).with_name('park.py')) and plan['plan']==sha(TRIALS/'plan.md')
         and plan['maps']==sha(MAP) and plan['source']==sha(SOURCE/'故障.csv'),'design changed')
    rows=[];faults=[]
    for r,scene in jobs():
        if partial and not path(base,r).is_file(): continue
        row,events=score(base,r)
        rows.append(row)
        faults.extend(events)
    return rows,faults


def table(file,rows,fields=None):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data=f.getvalue().encode('utf-8-sig')
    if file.exists():
        need(file.read_bytes()==data,'different results '+file.name)
    else:
        with file.open('xb') as stream:stream.write(data)


def compare(rows):
    original={(r['id'],r['model'],r['mode']):r for r in rows if r['brake']=='fixed'}
    pairs=[]
    for r in rows:
        if r['brake']!='ramp':continue
        key={k:r[k] for k in ('id','model','mode')}
        f=original[tuple(key.values())]
        need(f['detected_ms']==r['detected_ms'],'stimulus changed')
        for name in ('old_end_ms','first_stop_ms','lost','invalid_after','shift_mm','heading_deg','max_peak_nm','peak_slip_mm_s','zero_load'):
            key['fixed_'+name]=f[name]
            key['ramp_'+name]=r[name]
            key['delta_'+name]=r[name]-f[name]
        pairs.append(key)
    return pairs


def main():
    offline()
    base=Path(sys.argv[1])
    partial='--partial' in sys.argv
    rows,events=collect(base,partial)
    print('cases',len(rows),'losses',len(events))
    for k in ('permits','invalid_review','lost','invalid_after','final_still','shift_mm','peak_slip_mm_s','heading_deg',
              'min_normal_n','zero_load','max_mm_s','max_rad_s','observed_false_after','observed_miss_after','peak_after_nm','over_after'):
        a=np.array([r[k] for r in rows])
        print(k,'sum, min, median, max, nonzero, max_id:',round(float(a.sum()),5),float(a.min()),float(np.median(a)),
            float(a.max()),int((a!=0).sum()),rows[a.argmax()]['file'])
    if not partial:
        need(len(rows)==480,'coverage')
        table(base/'逐次.csv',rows)
        table(base/'再动.csv',events,fields=['id','label','model','mode','brake','loss_from_fault_ms','loss_ms','recovered_ms','invalid_ms',
              'peak_mm_s','peak_rad_s','exceed_samples'])
        table(base/'配对.csv',compare(rows))

if __name__=='__main__':main()
