"""Authenticated physical camera and primary IMU streams. Never export pixels."""
import csv,json,hashlib,gzip
from pathlib import Path
from functools import lru_cache
import numpy as np
from s2r_transfer import sessions
from s2r_passage import ground_eyes as eyes,ground_raw as source
from s2r_visibility.stamp_data import V,SESSIONS,segment
from s2r_prefix.vision_motion import matched
from .sync_math import M,GRID,quality,integral,gaps,match
require=sessions.require
A=V/'长程返航01'
TABLE=A/'原始恢复/清单.csv'
STREAM=A/'原始遥测/分片.csv'
PREV=V/'交付余量01/stamp/原帧.csv'
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_mapshift/sync'
PINS={TABLE:'0bc0a54cfa2441a5cc616542845aa176853156e8b6153a0ef6a1d15bf594f801',
      STREAM:'d63e4c80ab44503609a9694062bf807ed986ebfdc25b4d84509d6f869d9cad1d',
      PREV:'1f143b0507159d695ba79c92d610614456dc388ecd334578a94ad6d8f7e3575d'}
TRAIN=('C_L1','C_L2','C_L3','C_L4','C_R1','C_R2')
REPLAY=('C_ML','C_MR','D1L','D1R','D2L','D2R')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
@lru_cache
def metadata():
    require(all(sha(p)==h for p,h in PINS.items()),'input inventory')
    return ({(r['sid'],r['rel']):r['sha256'] for r in read(TABLE)},
            [r for r in read(STREAM) if r['chain']=='raw' and r['topic']=='imu'],
            {r['sha256'] for r in read(PREV)})
@lru_cache
def signed(s,rel):
    p=SESSIONS[s]/rel
    h=metadata()[0][s,rel]
    require(p.resolve()==p and sha(p)==h,'segment changed '+rel)
    return p,h

@lru_cache
def clips(s):
    root=SESSIONS[s];meta=root/'session.json'
    require(sha(meta)==sessions.SOURCES[s][2][0] and sessions.match(s,json.loads(meta.read_text())),'session')
    if s=='D':
        require(sha(source.PAD)==source.PINS[source.PAD],'gamepad')
        with np.load(source.PAD) as z:
            require(z['gamepad_fields'].tolist()==['x','y','yaw'] and
                    z['turn_direction'].tolist()==['CCW','CW','CCW','CW'],'inputs')
            return z['turn_command_board_ns'],z['gamepad_board_ns'],z['gamepad'][:,2]
    return None

def bounds(event):
    sid=event[0];root=SESSIONS[sid];d=clips(sid)
    if sid=='D':
        j=REPLAY.index(event)-2
        a,b=d[0][j]
        return int(a)-300*M,int(b)+350*M,'board',sha(source.PAD),'manual'
    if event in TRAIN:
        tag='原地'+('左' if event[2]=='L' else '右')+'转60度_00'+event[3]
        path=root/'自动补录'/tag/'trial.json'
        row=json.loads(path.read_text())
        require(row['capture_id']==sessions.SOURCES['C'][1] and row['urdf_sha256']==sessions.SHA,'trial')
        flag=row['execution_status']
    else:
        tag='原地'+('左' if event[-1]=='L' else '右')+'旋_001'
        path=root/'分动作数据'/tag/'manifest.json'
        row=json.loads(path.read_text())
        require(Path(row['session'])==root,'marker')
        flag=row['status']
    return row['start_ns'],row['end_ns'],'host',sha(path),flag

@lru_cache
def starts(s,cam,kind):
    key='host_rx_mono_ns' if kind=='host' else 'board_unix_ns'
    result=[]
    for f in sorted((SESSIONS[s]/'同步影像'/cam).glob('0*.jsonl')):
        signed(s,str(f.relative_to(SESSIONS[s])))
        with f.open('rb') as stream:result.append(json.loads(stream.readline())[key])
    require(np.all(np.diff(result)>0),'times')
    return np.asarray(result)

def selected(event,cam):
    s=event[0];a,b,kind,*_=bounds(event)
    key='host_rx_mono_ns' if kind=='host' else 'board_unix_ns'
    prefix=starts(s,cam,kind)
    frames=[]
    for i in range(max(1,prefix.searchsorted(a,'right')),prefix.searchsorted(b)+1):
        for r in segment(s,cam,i):
            if not a<=r[key]<b:continue
            require(r['jpeg_markers'] and r['v4l2_flags']==0x12001 and r['board_unix_ns'] is not None,'jpeg clock')
            frames.append(dict(session=s,camera=cam,segment=i,idx=r['idx'],seq=r['sequence'],
                mono=r['v4l2_mono_ns'],t=r['board_unix_ns'],unc=r['clock_uncertainty_ns'],boot=r['epoch'],
                host=r['host_rx_mono_ns'],offset=r['offset_bytes'],length=r['length_bytes']))
    require(len(frames)>1 and len({f['boot'] for f in frames})==1,'window')
    return frames

def sensors(s,lo,hi):
    use=[r for r in metadata()[1] if r['sid']==s and int(r['last_ns'])>=lo and int(r['first_ns'])<=hi]
    imu=[];cmd=[];sources={}
    for r in use:
        f,h=signed(s,f"raw/{int(r['segment']):06d}.jsonl.gz")
        sources[f.name]=h
        with gzip.open(f,'rb') as g:
            for line in g:
                if b'"latentos/imu"' not in line and b'"latentos/mc/se2_velocity_command"' not in line:continue
                _,host,topic,raw=json.loads(line)
                k=sessions.TOPICS[topic]
                t,x=sessions.decode(k,bytes.fromhex(raw))
                if k=='imu':imu.append((t,host,x[3:6]))
                else:cmd.append((t,x[2]))
    times,host,omega=map(np.array,zip(*imu))
    ct,cy=map(np.array,zip(*cmd))
    require(np.all(np.diff(times)>0) and np.all(np.diff(ct)>0),'ordered')
    return times,host,omega,ct,cy,sources

def nearest_past(times,values,target):
    j=times.searchsorted(target,'right')-1
    return float(values[j]) if j>=0 and 0<=target-times[j]<=100*M else None

def visual(frames,model):
    cam=frames[0]['camera']
    prev=None;data=[];src={}
    for r in frames:
        key=f"同步影像/{cam}/{r['segment']:07d}"
        for ext in ('.mjpg','.jsonl'):src[key+ext]=signed(r['session'],key+ext)[1]
        img=eyes.decode(r)
        if prev is not None:
            state=quality(old,r)
            count=0;value=None
            if state=='ok':
                x,y,cells,closure=matched(prev,img)
                count=len(x)
                if count<18 or np.any(np.ptp(x,0)<[180.,70.]):state='few'
                else:
                    try:value=np.degrees(eyes.inverse(x,y,cam,model[cam,'clock'],(r['t']-old['t'])/M))
                    except ValueError:state='degenerate'
            data.append((state,count,value))
        prev=img;old=r
    return data,src

def process(event):
    sid=event[0]
    model=eyes.camera_model()
    frames=[selected(event,c) for c in eyes.CAMS]
    # Commit the two estimates before comparing to angular rates.
    visuals=[visual(f,model) for f in frames]
    lo=min(f[0]['t'] for f in frames)-200*M
    hi=max(f[-1]['t'] for f in frames)+200*M
    t,h,w,ct,cy,src=sensors(sid,lo,hi)
    ledger=[];side=[];clips_d=clips(sid)
    for f,(tracks,provenance) in zip(frames,visuals):
        src.update(provenance)
        for x in f:
            ledger.append(dict(event=event,**x,in_history=int(x['sha256'] in metadata()[2])))
        intervals=[]
        for a,b,(state,count,v) in zip(f[:-1],f[1:],tracks):
            status,late=gaps(t,h,a['t'],b['t'])
            if state=='ok':state=status
            intervals.append(dict(a=a['t'],b=b['t'],seq=b['seq'],count=count,state=state,
                gap=int(late),camera_late=int(b['host']-a['host']>150*M),value=v))
        side.append(intervals)
    source_rows=[];usable=[]
    pairs=match(*[[r['b'] for r in z] for z in side],12*M)
    candidates=[(i,j) for i,j in pairs]
    for k in range(2):
        missing=sorted(set(range(len(side[k])))-{p[k] for p in pairs})
        candidates.extend((i,None) if k==0 else (None,i) for i in missing)
    for i,j in candidates:
        x=side[0][i] if i is not None else None
        y=side[1][j] if j is not None else None
        status='orphan'
        delta=None
        if x and y:
            delta=max(abs(x['a']-y['a']),abs(x['b']-y['b']))/M
            status='skew' if delta>12 else x['state'] if x['state']!='ok' else y['state']
        row=dict(event=event,state=status,skew_ms=delta)
        for z,k in [(x,'rear'),(y,'front')]:
            for field in ('a','b','seq','count','state','gap','camera_late'):
                row[k+'_'+field]=z[field] if z else None
        midpoint=((x or y)['a']+(x or y)['b'])//2
        row['command']=nearest_past(ct,cy,midpoint)
        row['pad']=nearest_past(*clips_d[1:],midpoint) if sid=='D' else None
        row['signed']=int(np.sign(row['command'])) if row['command'] and abs(row['command'])>.02 else 0
        source_rows.append(row)
        if status=='ok':
            usable.append((row,[x['a'],y['a']],[x['b'],y['b']],[x['value'],y['value']]))
    if usable:
        rows,a,b,v=zip(*usable)
        g=np.degrees(integral(t,w,np.array(a)[:,:,None]+GRID*M,np.array(b)[:,:,None]+GRID*M))
        for r,obs,pred in zip(rows,v,g):
            r['obs']=np.asarray(obs)
            r['gyro']=pred
    return event,source_rows,ledger,dict(window=bounds(event),inputs=src,imu_records=len(t),command_records=len(ct),
                                   cameras=len(ledger),usable=len(usable))
