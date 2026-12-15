"""Board-time match of the existing D image catalog to read-only telemetry."""
import csv,sys,json
from pathlib import Path
import numpy as np
from s2r_transfer.sessions import SOURCES,BASE,NAMES,match,require,sha,decode
from s2r_sweep.clock_math import jumps,MS
from .motion_math import bounds,asof,kind,mode

SITE=SOURCES['D'][0]
DIR=BASE/'P30W_运动采集'/SITE
BACK=BASE/'P30W_仿真训练'/SITE
GUARD=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_lighting/guard/正式/逐帧.csv'
SOURCE=BACK/'备份/全场母源.npz'
CLK=BACK/'视觉/本台图像时序01/frames.jsonl'
PAD=DIR/'速度控制权/候选速度原包.jsonl'
PINS={GUARD:'89c855adc3fe8cef1d70c6d349466f431529552a59e69a657beb9c14082e8ae2',
      SOURCE:'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
      CLK:'78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6',
      PAD:'1e7c41a6bdf4809a0566eaff460944f881bc0da85b362194dacfbac18dd94e44',
      DIR/'session.json':SOURCES['D'][2][0]}
CAMS=('video0','video2')
LIMIT={'imu':10,'state':4,'target':4,'cmd':50,'pad':61}
S,E=1843,1934


def dump(p,doc):
    with p.open('x',encoding='utf8') as f:
        json.dump(doc,f,default=lambda x:x.item(),allow_nan=False,indent=2,ensure_ascii=False)
        f.write('\n')


def table(p,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def data():
    for p,h in PINS.items():require(sha(p)==h,'changed '+p.name)
    require(match('D',json.loads((DIR/'session.json').read_text())),'session')
    with GUARD.open(encoding='utf8') as f:rows=[r for r in csv.DictReader(f) if r['event'].startswith('D')]
    clocks=[json.loads(s) for s in CLK.read_text().splitlines()]
    require(len(rows)==len(clocks)==10602,'catalog')
    for j,(r,c) in enumerate(zip(rows,clocks)):
        require(r['camera']==c['camera']==CAMS[j%2] and int(r['seq'])==c['seq']==j//2 and
                int(r['board_ns'])==c['board_ns'] and r['jpeg_sha256']==c['sha256'] and
                int(r['segment'])==c['segment'] and int(r['idx'])==c['idx'],'camera identity')
    pad=[]
    for s in PAD.read_text().splitlines():
        r=json.loads(s);t,u=decode('cmd',bytes.fromhex(r['raw']))
        require(r['source']=='gamepad' and t==r['board'] and u==(r['x'],r['y'],r['yaw']),'pad')
        pad.append((t,u))
    require(len(pad)==4098,'pad records')
    with np.load(SOURCE) as z:
        require(z['joint_names'].tolist()==NAMES and list(z['imu_fields'][3:6])==['wx','wy','wz']
                and list(z['cmd_fields'])==['vx','vy','yaw_rate'],'axis')
        times={k:z[s+'send_ns'] for k,s in [('imu','raw_imu_'),('state',''),('target','raw_target_'),('cmd','raw_cmd_')]}
        raw=dict(imu=z['raw_imu'],state=z['dq'],target=z['raw_target'],cmd=z['raw_cmd'])
        require(np.isfinite(z['q']).all() and np.isfinite(z['tau']).all() and not z['err_num'].any(),'joint values')
    times['pad']=np.array([t for t,u in pad]);raw['pad']=np.array([u for t,u in pad])
    require(all(len(raw[k])==len(t) and np.isfinite(raw[k]).all() for k,t in times.items())
            and raw['state'].shape[1:]==(16,) and raw['target'].shape[1:]==(16,7),'source shape')
    return rows,clocks,times,raw


def join(rows,clocks,times,raw):
    frames=np.array([r['board_ns'] for r in clocks])
    pos={k:asof(t,frames,LIMIT[k]*MS) for k,t in times.items()}
    for n,(r,c) in enumerate(zip(rows,clocks)):
        t=frames[n]
        d=dict(event=r['event'],camera=r['camera'],seq=c['seq'],board_ns=t,reason=r['reason'],
            old=int(r['old']),candidate=int(r['candidate']),added=int(r['added']),score=int(r['score']),
            strict=int(c['strict']),invalid_clock='|'.join(c['invalid']),jpeg_sha256=r['jpeg_sha256'])
        d['imu_previous_host_gap_ms']=c['refs']['imu']['previous_host_gap_ns']/MS
        d['label']=kind(d['old'],d['candidate'],d['added'])
        v={}
        for key,tick in times.items():
            ix=pos[key][0][n];valid=bool(pos[key][1][n])
            stamp=tick[ix] if ix>=0 else None
            if key in c['refs']:require(stamp==c['refs'][key]['stamp_ns'],'indexed stamp '+key)
            d[key+'_ns']=stamp
            d[key+'_index']=ix if ix>=0 else None
            d[key+'_age_ms']=(t-stamp)/MS if ix>=0 else None
            d[key+'_ok']=int(valid)
            if valid:v[key]=raw[key][ix]
        ok=all(k in v for k in ('imu','state','target'))
        d['three']=int(ok)
        if 'imu' in v:
            gyro=v['imu'][3:6]
            d.update(wx=gyro[0],wy=gyro[1],wz=gyro[2],spin=np.linalg.norm(gyro))
        if 'state' in v:
            vel=abs(v['state'])
            d.update(max_leg_dq=vel[np.arange(16)%4!=3].max(),max_wheel_dq=vel[3::4].max())
        if 'target' in v:d['target_wheel_max']=abs(v['target'][3::4,1]).max()
        for k in ('cmd','pad'):
            if k in v:d.update({k+'_'+a:x for a,x in zip(('x','y','yaw'),v[k])})
        d['motion']=mode(True,d['wz'],d['spin'],d['max_leg_dq'],d['max_wheel_dq'],abs(v['cmd']).max(),
           d['target_wheel_max']) if ok and 'cmd' in v else 'unknown'
        yield d


def stats(rows):
    for camera in (*CAMS,'both'):
        for label in ('alarm','invalid','added','clear','all'):
            x=[r for r in rows if (camera=='both' or r['camera']==camera) and (label=='all' or r['label']==label)]
            z=dict(camera=camera,label=label,n=len(x))
            for k in (*[k+'_ok' for k in LIMIT],'three','strict'):
                z[k]=sum(int(r[k]) for r in x)
            for k in ('turn','quiet','other','unknown'):z[k]=sum(r['motion']==k for r in x)
            for key in ('wz','spin','max_leg_dq','max_wheel_dq','target_wheel_max','cmd_yaw','pad_yaw'):
                y=np.abs([r[key] for r in x if key in r])
                for a,p in [('median',50),('p95',95),('max',100)]:
                    z[key+'_'+a]=np.percentile(y,p) if len(y) else None
            yield z


def windows(series,times,raw):
    local=series[2*S+1:2*E+2:2]
    require(len(local)==92 and all(r['reason']=='six' and r['label']=='invalid' for r in local)
            and series[2*S-1]['reason']!='six' and series[2*E+3]['reason']!='six','fixed interval')
    a,b=local[0]['board_ns'],local[-1]['board_ns']
    records=[]
    for name,x,y in [('full',None,None),('long',a,b)]:
        for k,t in times.items():
            lo,hi=bounds(t,x,y) if x is not None else (0,len(t))
            values=raw[k][lo:hi]
            v=dict(scope=name,stream=k,lo=lo,hi_exclusive=hi,n=hi-lo,start_ns=t[lo] if hi>lo else None,
                end_ns=t[hi-1] if hi>lo else None,limit_ms=LIMIT[k],max_gap_ms=None,gaps=None)
            if len(values)>1:
                gaps=np.diff(t[lo:hi])
                v.update(max_gap_ms=gaps.max()/MS,gaps=(gaps>LIMIT[k]*MS).sum(),median_gap_ms=np.median(gaps)/MS)
                if k=='imu':v.update(wz_peak=abs(values[:,5]).max(),spin_peak=np.linalg.norm(values[:,3:6],axis=1).max(),
                       exact_repeats=(np.diff(values,axis=0)==0).all(axis=1).sum(),distinct_imu=len(np.unique(values,axis=0)))
                if k=='target':v.update(mit_jumps=jumps(values),target_peak=abs(values[:,3::4,1]).max())
                if k=='state':
                    i,j=np.unravel_index(np.abs(values).argmax(),values.shape)
                    v.update(joint_peak=abs(values[i,j]),peak_row=lo+i,peak_axis=j,peak_name=NAMES[j],peak_ns=t[lo+i])
                if k in ('cmd','pad'):v.update(abs_cmd_max=abs(values).max(),nonzero=(values!=0).any(1).sum())
            records.append(v)
    j=local[0]['state_index'];idx=int(abs(raw['state'][j]).argmax())
    prior=dict(index=j,axis=idx,joint=NAMES[idx],stamp_ns=times['state'][j],age_ms=(a-times['state'][j])/MS,
               velocity=raw['state'][j,idx])
    sensitivity={}
    for name in ('imu','state','target','cmd'):
        tick=times[name]
        lo,hi=bounds(tick,a-150*MS,b+150*MS)
        vals=raw[name][lo:hi]
        if name=='target':vals=vals[:,3::4,1]
        if name=='imu':vals=np.linalg.norm(vals[:,3:6],axis=1)
        sensitivity[name]=dict(peak=np.abs(vals).max(),gap_ms=np.diff(tick[lo:hi]).max()/MS)
    return dict(a=a,b=b,span_ms=(b-a)/MS,previous_state=prior,
        expanded_150ms=sensitivity,long_stats=list(stats(local))[9]),records


def run(dest):
    rows,clocks,times,raw=data()
    frames=list(join(rows,clocks,times,raw))
    counts=list(stats(frames))
    long,streams=windows(frames,times,raw)
    from .motion_image import inspect
    images,sides=inspect(clocks,frames)
    dest.mkdir()
    sizes={}
    for name,records in [('对齐',frames),('覆盖',counts),('原频',streams),('长段',images)]:
        table(dest/(name+'.csv'),records)
        sizes[name]=len(records)
    dump(dest/'摘要.json',dict(offline=True,thresholds_ms=LIMIT,sources={k.name:h for k,h in PINS.items()},
          long=long,images=sides,counts=sizes))
    print('MATCH motion',sizes)


if __name__=='__main__':run(Path(sys.argv[1]))
