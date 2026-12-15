"""Rebuild signed checks from retained trajectories, without rerunning control."""
import sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_dispatch.audit import trial,csv_out
from .ground import sha,require,verify,load,matrix,SURF,d,sim


def yaw(q):
    w,x,y,z=q[...,3:7].T
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def spans(times,mask):
    a=np.diff(np.r_[0,np.asarray(mask,dtype=int),0])
    return list(zip(times[np.flatnonzero(a==1)],
                    times[np.flatnonzero(a==-1)-1],strict=True))


def angle(q,h):
    a=yaw(q)-h
    return abs(np.rad2deg(np.arctan2(np.sin(a),np.cos(a))))


def check(z,t,goal):
    """Time of first maximum and extrema over all physics steps, both edges included."""
    spin=np.linalg.norm(z[:,10:13],axis=1)
    xy=np.hypot(*z[:,7:9].T)
    pos=math.nan if goal is None else 1000*np.linalg.norm(z[:,:2]-goal[0],axis=1).max()
    deg=math.nan if goal is None else angle(z,goal[1]).max()
    speed=xy.max()*1000
    ok=spin.max()<=.05 and speed<=10 and (goal is None or (pos<=80 and deg<=5))
    return dict(samples=len(z),peak_ms=t-(len(z)-1-int(np.argmax(spin)))/2,
                first_xyz_ms=None if spin.max()<=.05 else t-(len(z)-1-int(np.argmax(spin>.05)))/2,
                xyz=spin.max(),z_abs=abs(z[:,12]).max(),sample_xyz=spin[::40].max(),
                speed_full_mm_s=speed,mm_full=pos if goal else None,deg_full=deg if goal else None,
                strict=int(ok))


def analyze(args):
    dest,spec,rec=args
    site,surface,model,rule=[rec[k] for k in ('site','surface','dynamics','rule')]
    f=dest/surface/rule/(site+'_'+model+'_hybrid_normal')
    require(rec==load(f/'物理.json') and sha(f/'case.json')==rec['case_sha']
            and sha(f/'evidence.npz')==rec['observations'],'provenance')
    record=load(f/'case.json')
    summary,acks,rest,lights=trial((f,spec,record))
    path=f/record['name']
    log=load(path/'review.json')
    with np.load(path/'trace.npz') as data:
        plant=data['plant']
        q=np.vstack([data['warm'][-1],plant[:,:13]])
        ob=data['observations']
    t=np.arange(len(q))*20
    require(rec['clock_ms']==summary['ms']==t[-1] and summary['site']==site
            and summary['model']==model and rec['meta']['angle']==SURF[surface][0],'timings')
    context=dict(surface=surface,rule=rule)
    order=dict(site=site,model=model,**context)
    with np.load(f/'evidence.npz') as z:
        gyro,gate=z['gyro'],z['gate']
        friction,x=z['friction'],z['wheel_x']
        tm=gyro[:,0].astype(int)
        require(np.array_equal(gate[:,0],tm) and np.array_equal(gyro[:,1],tm-5) and
                np.array_equal(tm,np.arange(-3180,t[-1]+1,20)),'sensors')
        peaks=np.linalg.norm(gyro[:,2:],axis=1)
        rolling=np.r_[np.zeros(25,bool),np.lib.stride_tricks.sliding_window_view(peaks,26).max(1)<=.05]
        lead=gate[:,1].astype(bool)
        stop=lead & rolling if rule=='xyz' else lead
        require(np.array_equal(rolling,gate[:,2]) and np.array_equal(stop,gate[:,3])
                and np.array_equal((stop[1:]&stop[:-1])[158:-1],ob[:,6]),'safety stack')
        intervals=[]
        for start,end in spans(tm,lead & ~rolling & (tm>=0)):
            ix=(tm>=start)&(tm<=end)
            intervals.append(dict(**order,from_ms=start,to_ms=end,frames=int(ix.sum()),
                    active=int(rule=='xyz'),observation_max=peaks[(tm>=start-500)&(tm<=end)].max(),
                    x=q[start//20,0],y=q[start//20,1],heading_deg=np.rad2deg(yaw(q[start//20]))))
        left,right,value=load(dest/'冻结.json')['strip']
        expected=np.where(SURF[surface][1] & (x>=left) & (x<right),value,1.)
        require(np.logical_or(friction==0,friction==expected).all(),'material')
        mu=friction[159:]
        low=(mu==.24).any(1)
        mixed=low & (mu==1.).any(1)
        for item in acks+rest:
            j=item['ms']//20
            ack='index' in item
            size=25 if ack else 125
            goal=log['tasks'][item['index']][1:3] if ack else None
            a=z['ms_'+str(item['ms'])]
            require(len(a)==size*40+1 and np.array_equal(a[::40],q[j-size:j+1]),'truth window')
            sel=(tm>=item['ms']-20*size)&(tm<=item['ms'])
            require(sel.sum()==size+1 and np.array_equal(gyro[sel,2:][1:],a[30::40,10:13]),'imu')
            item.update(context,**check(a,item['ms'],goal),observed_xyz=peaks[sel].max(),
                      observed_ok=int(peaks[sel].max()<=.05))
            if rule=='xyz':require(item['observed_ok'],'missing measurement')
    trigger=summary['trigger']
    exposed=(t>=trigger)&(t<=(rest[0]['ms'] if rest else t[-1])) if trigger is not None else np.zeros(len(t),bool)
    review=next((e for e in log['events'] if e['status']=='REVIEW'),None)
    i=review['ms']//20 if review else len(q)-1
    k=review['requested'] if review else log['events'][-1]['requested']
    target=log['tasks'][k]
    mismatch=sum(not i['strict'] for i in acks)
    restart=sum(not i['strict'] for i in rest)
    summary.update(context,terrain_deg=SURF[surface][0],belt=int(SURF[surface][1]),
            low_mu_frames=int(low.sum()),mixed_frames=int(mixed.sum()),low_mu_first_ms=int(t[low][0]) if low.any() else None,
            mixed_at_trigger=int(mixed[trigger//20]) if trigger is not None else None,
            low_at_trigger=int(low[trigger//20]) if trigger is not None else None,
            mixed_exposed_frames=int((exposed&mixed).sum()),exposed_frames=int(exposed.sum()),
            first_resume_ms=rest[0]['ms'] if rest else None,
            end_task=k,eval_ms=int(t[i]),eval_x=q[i,0],eval_y=q[i,1],eval_z=q[i,2],
            eval_deg=np.rad2deg(yaw(q[i])),eval_error_mm=np.linalg.norm(q[i,:2]-target[1])*1000,
            eval_error_deg=angle(q[i],target[2]),final_x=q[-1,0],final_y=q[-1,1],
            heading_deg=np.rad2deg(yaw(q[-1])),max_tilt_deg=np.rad2deg(np.arccos(
              np.clip(1-2*np.sum(q[:,4:6]**2,axis=1),-1.,1.))).max(),
            veto_frames=sum(r['frames'] for r in intervals),veto_spans=len(intervals),
            first_veto_ms=int(intervals[0]['from_ms']) if intervals else None,
            ack_bad=mismatch,resume_bad=restart,
            strict=int(summary['pass_checks'] and not mismatch and not restart),
            origin=','.join(map(str,log['origin'])) if log['origin'] else '')
    return summary,acks,rest,intervals


def paired(data):
    pairs=[]
    for (a,aa,ar,_),(b,ba,br,_) in zip(data[::2],data[1::2],strict=True):
        keys=['site','surface','model']
        ctx={k:a[k] for k in keys}
        require(all(v==b[k] for k,v in ctx.items()) and a['rule']=='base' and b['rule']=='xyz','pair')
        delta=[]
        for u,v in zip(aa,ba):
            require(u['action']==v['action'],'action mismatch')
            delta.append(v['ms']-u['ms'])
        pairs.append(dict(**ctx,base_end=a['reason'],xyz_end=b['reason'],
            same_cross=int(a['trigger']==b['trigger'] and a['origin']==b['origin'] and a['trigger'] is not None),
            base_ms=a['ms'],xyz_ms=b['ms'],common_acks=len(delta),shifted=sum(t!=0 for t in delta),
            max_shift_abs_ms=max(map(abs,delta),default=None),
            delta_resume_ms=br[0]['ms']-ar[0]['ms'] if ar and br else None,
            delta_return_ms=b['ms']-a['ms'] if a['returned'] and b['returned'] else None,
            base_pass=a['pass_checks'],xyz_pass=b['pass_checks'],base_strict=a['strict'],xyz_strict=b['strict'],
            base_bad=a['ack_bad']+a['resume_bad'],xyz_bad=b['ack_bad']+b['resume_bad']))
    return pairs


def run(dest):
    d.offline()
    scenes=verify(dest)
    records=load(dest/'运行.json')
    require([(r['site'],r['surface'],r['dynamics'],r['rule']) for r in records]==matrix(scenes),'manifest')
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(analyze,[(dest,scenes[r['site']],r) for r in records]))
    rows=[r[0] for r in data]
    tables=[rows]+[[v for r in data for v in r[k]] for k in range(1,4)]+[paired(data)]
    for label,table in zip(['任务','回执','恢复','三轴附加拒绝','对照'],tables,strict=True):
        if table:csv_out(dest/(label+'.csv'),table)
        print(label,len(table))
    for key in SURF:
        for rule in ('base','xyz'):
            a=[x for x in rows if x['surface']==key and x['rule']==rule]
            print(key,rule,[sum(p[v] for p in a) for v in ('acks','pass_checks','strict','ack_bad','resume_bad')])
    sim.write(dest/'核验.json',dict(source=sha(Path(__file__)),inputs=sha(dest/'运行.json'),
        outputs={f.name:sha(f) for f in dest.glob('*.csv')}))


if __name__=='__main__':run(Path(sys.argv[1]))
