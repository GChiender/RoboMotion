"""Score observations after checking the image-only event lock."""
import sys,json
from pathlib import Path
import numpy as np
from .optic import table,offline,f
from .optic_lock import read,settled

LOCK='e5b97e945b141e5440feb32542c62f4d3d5ec33ca5fc61cd217a9f90acf2ef79'
MODELS=('sr9','selected')


def heading(q):
    norm=np.linalg.norm(q,axis=1)
    if not np.all(abs(norm-1)<.001):raise ValueError('quaternion')
    x,y,z,w=(q/norm[:,None]).T
    return np.degrees(np.unwrap(np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z))))


def wz(t,w):
    return np.degrees(np.r_[0.,np.cumsum((w[1:]+w[:-1])*.5*np.diff(t)/1e9)])


def trace(t,a,limit):
    if not np.all((np.diff(t)>0)&(np.diff(t)<=limit)) or not np.all(np.isfinite(a)):
        raise ValueError('clock or missing')
    def interp(q):
        q=np.asarray(q,dtype=np.int64)
        if np.any(q<t[0]) or np.any(q>t[-1]):raise ValueError('no extrapolation')
        return np.interp(q-t[0],t-t[0],a)
    return interp


def validate(out):
    fp=out/'视觉锁定.json'
    if f.digest(fp)!=LOCK:raise ValueError('event lock')
    spec=json.loads(fp.read_text())
    for base,group in [(out,'files'),(Path(__file__).resolve().parent,'code')]:
        if any(f.digest(base/k)!=v for k,v in spec[group].items()):raise ValueError('changed '+group)


def references(out,check_only=False):
    imu=f.RAW/'主操作段_原频率.npz'
    if f.digest(imu)!=f.NPZ:raise ValueError('IMU hash')
    files={str(imu.relative_to(f.LAB)):f.NPZ}
    times={};flows={}
    with np.load(imu) as z:
        if list(z['imu_fields'])!='ax ay az wx wy wz qx qy qz qw'.split():raise ValueError('IMU fields')
        for c in f.CAMS:
            rows=read(out/(c+'.csv'))
            times[c]=np.asarray([int(r['board_ns']) for r in rows])
            flows[c]=np.asarray([float(r['dx']) for r in rows])
            if not np.array_equal(times[c][z[c+'_sequence']],z[c+'_board_ns']):raise ValueError('video clock')
        t=z['imu_board_ns']
        ref={'imu':trace(t,heading(z['imu'][:,6:]),6_000_000),
             'wz':trace(t,wz(t,z['imu'][:,5]),6_000_000)}
    folder=out.parent.parent/'原厂策略闭环/步态分解01/闭环'
    runs={}
    for tag in ['D1','D2']:
        sim=dict(ref)
        for name in MODELS:
            fp=folder/(tag+'_'+name+'.npz')
            files[str(fp.relative_to(f.LAB))]=f.digest(fp)
            with np.load(fp) as z:
                a=heading(z['sim'][:,[4,5,6,3]])
                if not np.allclose(a-a[0],np.degrees(z['relative_angle']),atol=1e-6):raise ValueError('sim yaw')
                sim[name]=trace(z['board'],a,20_000_000)
        runs[tag]=sim
    if check_only:
        if files!=json.loads((out/"计分来源.json").read_text()):raise ValueError("input changes")
        return runs,times,flows
    with (out/'计分来源.json').open('x') as fp:
        json.dump(files,fp,indent=2,ensure_ascii=False)
    return runs,times,flows


def group(e):return 'D1' if int(e)<=2 else 'D2'


def compare(runs):
    return list(runs['D1'])


def stats(runs,times,flows,windows):
    res=[];curves=[]
    for e in sorted({r['event'] for r in windows}):
        x,y=sorted([r for r in windows if r['event']==e],key=lambda r:r['camera'])
        g=group(e)
        a,b=int(x['first']),int(x['last'])
        start,end=(int(x['start_ns'])+int(y['start_ns']))//2,(int(x['end_ns'])+int(y['end_ns']))//2
        px=[float(v['px_per_turn']) for v in [x,y]]
        theta=np.stack([np.cumsum(flows[c][a+1:b+1])*360/px[j] for j,c in enumerate(f.CAMS)])
        clock=(times['video0']+times['video2'])//2
        frame=clock[a+1:b+1]
        secs=(end-start)/1e9
        d=theta.mean(0)
        rest=max(int(x['rest_start_ns']),int(y['rest_start_ns'])) if x['rest_first'] and y['rest_first'] else None
        row=dict(group=g,event=e,start_ns=start,end_ns=end,rest_both_ns=rest,seconds=secs,
                 video0_deg=theta[0,-1],video2_deg=theta[1,-1],vision_deg=d[-1],
                 vision_dps=d[-1]/secs,vision_rest_after_ms=(rest-end)/1e6 if rest else None)
        track={}
        for name,fn in runs[g].items():
            v=fn(frame)-fn(start)
            track[name]=v
            row[name+'_deg']=v[-1]
            row[name+'_error_deg']=v[-1]-d[-1]
            row[name+'_dps']=v[-1]/secs
            row[name+'_rmse']=np.sqrt(np.mean((v-d)**2))
            row[name+'_extra_deg_at_image_rest']=fn(rest)-fn(end) if rest else None
            # First 5 consecutive intervals under the same angular proxy, sampled on the same camera clock.
            stop=int(x['rest_limit'])
            keep=[]
            for i in range(b,stop):
                try:keep.append(float(fn(clock[i])))
                except ValueError:break
            j=settled(np.r_[0.,np.diff(keep)]*np.mean(px)/360,0,len(keep))
            row[name+'_rest_after_ms']=(clock[b+j-1]-end)/1e6 if j is not None else None
        for k,t in enumerate(frame):
            curves.append(dict(group=g,event=e,seq=a+k+1,board_ns=t,video0_deg=theta[0,k],video2_deg=theta[1,k],
                               vision_deg=d[k],**{n:v[k] for n,v in track.items()}))
        res.append(row)
    return res,curves


def closures(runs,events):
    results=[]
    for r in events:
        g=group(r['event'])
        start,end=int(r['start_ns']),int(r['return_ns'])
        degree=int(r['degree'])
        secs=(end-start)/1e9
        out=dict(group=g,**r,vision_dps=degree/secs)
        for name,fn in runs[g].items():
            a=fn(start)
            diff=fn(end)-a
            bracket=sorted([fn(int(r[k]))-a-degree for k in ('left_ns','right_ns')])
            out[name+'_deg']=diff
            out[name+'_error_deg']=diff-degree
            out[name+'_dps']=diff/secs
            out[name+'_bracket_lo_deg'],out[name+'_bracket_hi_deg']=bracket
            out[name+'_bracket_contains']=int(bracket[0]<=0<=bracket[1])
        results.append(out)
    return results


def main(out):
    validate(out)
    runs,times,flows=references(out)
    res,curves=stats(runs,times,flows,read(out/'纯视觉长转.csv'))
    events=closures(runs,read(out/'双路回环.csv'))
    for title,rows in [('跨圈复核',events),('长转对照',res),('逐帧累计',curves)]:
        table(out/(title+'.csv'),rows)
    summary=[]
    for i in range(1,5):
        for k in [1,2]:
            rows=[r for r in events if int(r['event'])==i and int(r['turns'])==k]
            if not rows:continue
            row=dict(group=group(i),event=i,turns=k,n=len(rows),vision_dps_median=np.median([r['vision_dps'] for r in rows]),
                     camera_period_diff_max_ms=max(abs(float(r['period_diff_ms'])) for r in rows))
            for name in compare(runs):
                d=np.array([r[name+'_error_deg'] for r in rows])
                row[name+'_bias']=np.median(d)
                row[name+'_mae']=np.mean(abs(d))
                row[name+'_min']=np.min(d)
                row[name+'_max']=np.max(d)
                row[name+'_bracket_hits']=sum(r[name+'_bracket_contains'] for r in rows)
            summary.append(row)
    table(out/'回环汇总.csv',summary)
    for r in summary:
        print(r['event'],r['turns'],r['n'],{k:round(r[k+'_bias'],3) for k in compare(runs)})
    for r in res:
        print(r['event'],{k:round(float(v),3) if v is not None else None for k,v in r.items()
                         if k.endswith(('_deg','_after_ms'))})


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
