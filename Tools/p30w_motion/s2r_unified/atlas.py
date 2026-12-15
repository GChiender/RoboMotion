"""Self-contained, read-only replay of the P30W inspection matrix."""
import base64
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from s2r_pairpath.atlas import read, digest, require

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_unified/main'
TAGS='native startF startR releaseR front rear both cycle missing odd clear clean four seven'.split()
CAMERA={'startF','startR','releaseR','front','rear','both','cycle','odd','four','seven'}
QUALITY={'cycle':3,'four':4,'odd':7,'seven':7}

def classify(row):
    tag=row['profile']
    if tag in CAMERA:
        return 'caught' if row['identified']=='1' else 'miss'
    if tag in ('native','missing'):
        return 'review' if row['complete']=='0' else 'unexpected'
    if row['complete']!='1':
        return 'unexpected'
    return 'done' if row['qualified']=='1' else 'held'

def last_seen(clock,t):
    require(len(clock)>0 and np.isfinite(clock).all() and np.all(np.diff(clock)>0),"delivery clock")
    return np.searchsorted(clock,t,side="right")-1

def rear_pixels(folder,row,data):
    """Recover the first ten rear frames of this treatment, never a synthetic preview."""
    import hashlib
    file,=folder.rglob(row['site']+'-rgb.npz')
    require(digest(file)==row['rgb_sha'],'RGB digest')
    k=np.searchsorted(data[:,0],int(row['first_rx']))
    require(k+10<=len(data) and data[k,0]==int(row['first_rx']),'first repeat')
    with np.load(file) as frames:
        stamps=frames['clock'][2*k+1:2*k+20:2]
    require(np.array_equal(stamps[:,0],data[k:k+10,2]) and (stamps[:,1]==1).all(),'rear time')
    # Only read the prefix, since the complete route may have thousands of frames.
    with ZipFile(file) as z,z.open('rgb.npy') as f:
        require(np.lib.format.read_magic(f)==(1,0),'array version')
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        require(not fortran and shape[1:]==(54,96,3) and dtype==np.dtype('u1'),'RGB')
        size=54*96*3
        f.seek(2*k*size,1)
        rear=np.frombuffer(f.read(20*size),dtype=dtype).reshape(20,54,96,3)[1::2]
    period=QUALITY[row['profile']]
    require(np.array_equal(rear[:-period],rear[period:]),'quality wheel')
    buf=io.BytesIO()
    Image.fromarray(rear[0]).save(buf,'PNG')
    return dict(png=base64.b64encode(buf.getvalue()).decode('ascii'),
                sha=hashlib.sha256(rear.tobytes()).hexdigest(),times=data[k:k+10,0].astype(int).tolist(),
                quality=([70,85,95,80,92,75,88][:period]*4)[:10])

def unpack(root,row):
    s,p=row['site'],row['profile']
    folder=(root/'试验'/p/'4/ok'/s).resolve()
    f=(folder/row['source']).resolve()
    monitor=folder/'单穿/unified.npz'
    require(f.is_relative_to(folder) and f.name=='trace.npz' and digest(f)==row['trace']
            and digest(monitor)==row['monitor'],'trace or monitor digest')
    with np.load(monitor) as guard:
        data=guard['received']
        checks=guard['checks']
    with np.load(f) as a:
        state=a['plant']
        pose=np.vstack([a['warm'][-1,:2],state[:,:2]])
        obs=a['observations']
        cmd=a['command']
    n=len(state)
    require(n*20==int(row['end_ms']) and np.array_equal(obs[:,0],np.arange(n)*20)
            and len(data)==int(row['checked']) and len(checks)==int(row['checks']),'clock coverage')
    latch=np.flatnonzero(obs[:,18])
    require((str(latch[0]*20) if len(latch) else '')==row['fault_ms'],'veto mismatch')
    restart=int(row['prior_resume_ms'])
    lo,hi=6600,11400
    if p=='native':lo,hi=0,3000
    elif p in ('clear','startF','startR'):lo,hi=0,5400
    elif p=='releaseR':lo,hi=restart-1800,restart+2600
    elif p=='clean':hi=restart+800
    events=[]
    for key,label in [('first_rx','首对送达'),('fault_ms','锁止'),('first_release','初次放行'),
                      ('resume_ms','恢复'),('prior_resume_ms','原恢复点')]:
        if row[key] and (key!='prior_resume_ms' or p=='releaseR'):
            events.append([label,int(row[key])])
    if len(latch):
        for key,label in [('zero_ms','指令归零'),('quiet_ms','活动结束')]:
            events.append([label,int(row['fault_ms'])+int(row[key])])
    if p=='clear':events.append(['结束注入',2500])
    if p=='clean' and row['stop_ms']:events.append(['等待横穿',int(row['stop_ms'])])
    if p in ('startF','startR'):events.append(['结束注入',4500])
    if p in ('front','rear','both','cycle','four','seven','odd'):events.append(['结束注入',9900])
    hi=min(hi,(n-1)*20)
    require(0<=lo<hi and lo%20==hi%20==0,'cursor interval')
    t=np.arange(lo,hi+1,20)
    j=last_seen(data[:,0],t)
    i=t//20
    seen=data[j][:,[6,8,9]].copy()
    seen[j<0]=-1
    timeline=np.c_[np.rint(1000*pose[i]),np.rint(1000*cmd[i,2]),np.rint(1000*obs[i,5]),
        np.rint(1000*np.linalg.norm(state[i,7:9],axis=1)),seen,obs[i,18],obs[i,17]]
    require(np.isfinite(timeline).all() and np.isfinite(pose).all(),'cursor')
    track=pose[np.r_[np.arange(0,n,20),n]]
    fields={k:row[k] for k in ('mode','complete','qualified','reason','end_ms','visits',
            'fault_ms','zero_ms','quiet_ms','travel_mm','yaw_deg','first_rx','alert_ms','side',
            'period','from_rx_ms','requests','resume_ms','checked','max_age_ms','trace')}
    return dict(fields=fields,status=classify(row),begin=lo,timeline=timeline.astype(int).tolist(),
                path=np.rint(track*1000).astype(int).tolist(),
                events=sorted([[a,b] for a,b in events if lo<=b<=hi],key=lambda q:q[1]),
                jpeg=rear_pixels(folder,row,data) if p in QUALITY else None)

def render(root):
    root=Path(root)
    rows=read(root,'巡检/执行')
    bank=json.loads((root/'新布局.json').read_text())['maps']
    items={}
    order=[]
    for row in rows:
        s,p=row['site'],row['profile']
        require(s in bank and p in TAGS and bank[s]['id']==s and s.startswith('V') and s[1:].isdigit(),'layout')
        room={k:bank[s][k] for k in ('size','label','boxes','points','start')}
        runs=items.setdefault(s,dict(room=room,runs={}))['runs']
        require(p not in runs,'duplicate episode')
        runs[p]=unpack(root,row)
        order.append([s,p])
    require(order,'missing trials')
    for item in items.values():
        runs=item['runs']
        if 'seven' in runs and 'odd' in runs:
            require(runs['seven']['jpeg']==runs['odd']['jpeg'],'unpaired rear evidence')
    text=json.dumps(dict(items=items,order=order),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return Path(__file__).with_name('signal.html').read_text().replace('__DATA__',text.replace('<',r'\u003c'))

def main():
    action=sys.argv[1]
    root=HERE if len(sys.argv)==2 else Path(sys.argv[2])
    target=root/'巡检地图.html'
    require(action in ('build','verify'),'build or verify')
    if root.resolve()==HERE.resolve():
        rows=read(root,'巡检/执行')
        require(len(rows)==448 and {(r['site'],r['profile']) for r in rows}==
                {(f'V{i}',p) for i in range(701,733) for p in TAGS},'incomplete official matrix')
    content=render(root)
    if action=='build' and not target.exists():
        with target.open('x') as f:f.write(content)
    require(target.read_text()==content,'changed atlas')
    print('MATCH',len(read(root,'巡检/执行')),digest(target))

if __name__=='__main__':main()
