"""Paired, fixed-view partial-freeze check on immutable synthetic records only."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from s2r_scenecam.edge_eval import diagnose
from .texture import columns,judge,change,first,hints

BASE=Path(__file__).resolve().parents[3]/'unit_tests'
OLD=BASE/'task_p30w_s2r_waitstation/main/试验/ok'
REGISTER=BASE/'task_p30w_s2r_driveclock/patrol/正式/来源.csv'
PIN='2dc75645d5a89d3525c0af183657c5a7c0c5815839610a76e28041581d5cafa1'
WIDTHS=(1,6,9,10,12,18)
BRANCHES=[('left',0),*((s,k) for s in ('left','right') for k in WIDTHS),('right',96)]
TIMES=[129300,129800,129900]


def require(ok,msg):
    if not ok:raise ValueError(msg)


def digest(path):
    with path.open('rb') as f:return __import__('hashlib').file_digest(f,'sha256').hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def roster():
    require(digest(REGISTER)==PIN,'register')
    data=[r for r in read(REGISTER) if r['arm']=='baseline']
    require([r['site'] for r in data]==[f'K{i}' for i in range(601,633)],'roster')
    return data


def load(src):
    s=src['site'];root=OLD/s
    f,=root.rglob(s+'-rgb.npz')
    design=root/'单穿/设计.json'
    receipt=root/'核验/单穿.csv'
    trace=root/src['source'];asyncfile=trace.parents[1]/'async.npz'
    for file,key in [(f,'rgb'),(design,'design'),(receipt,'score'),(trace,'trace')]:
        require(file.resolve().is_relative_to(root) and digest(file)==src[key],s+' '+key)
    d=json.loads(design.read_text());r,=read(receipt)
    b,name,k=d['jobs'][0][:3]
    cfg=d['cases'][b]['cfg']['conditions'][k][name]
    require(s==name==r['site'] and not d['device'] and r['device']=='0' and cfg['target'],'trial')
    require(digest(asyncfile)==r['async_sha'] and r['rgb']==src['rgb'] and r['trace']==src['trace'],'camera schedule')
    body,=root.rglob(s+'-body.npz')
    require(digest(body)==r['pose'],'body checksum')
    with np.load(body) as db:
        pose=db['q']
    # Reconstruct the single crossing on the 0.5 ms body grid independently.
    offset=.5*np.arange(len(pose))-cfg['reference']
    require(cfg['reference']==cfg['at']+cfg['start'] and offset[-1]>=1440,'crossing clock')
    ii=(offset>=-3648)&(offset<1440)
    x,y,h=cfg['anchor']
    dt=offset[ii]
    lat=cfg['side']*np.where(dt<-1648,-3+.000625*(dt+3648),np.where(dt<0,-.72+1.03*dt/1648,(dt-720)/1000))
    dx=x+cfg['distance']*np.cos(h)-lat*np.sin(h)-pose[ii,0]
    dy=y+cfg['distance']*np.sin(h)+lat*np.cos(h)-pose[ii,1]
    a,b0,c0,e=pose[ii,3:7].T
    angle=np.arctan2(2*(a*e+b0*c0),1-2*(c0*c0+e*e))
    forward=np.round(dx*np.cos(angle)+dy*np.sin(angle),2)
    across=np.round(dy*np.cos(angle)-dx*np.sin(angle),2)
    inside=(forward>=-.4)&(forward<=1.9)&(np.abs(across)<=.84)
    stamp=float(np.flatnonzero(ii)[np.flatnonzero(inside)[0]]*.5) if inside.any() else None
    require(stamp==(float(r['entry_ms']) if r['entry_ms'] else None),s+' zone entry '+str(stamp))
    with np.load(f) as a:
        c=a['clock']
        # Decode both cameras to check the pairing, use only the front.
        pixels=a['rgb'][::2].copy()
    indices=np.arange(len(c))
    require(len(c)==len(pixels)*2==int(r['exact_frames']) and
            np.array_equal(c[:,:2],np.c_[indices//2*100,indices%2]),'paired clocks')
    with np.load(trace) as a,np.load(asyncfile) as b:
        ob=a['observations'];cap=b['capture']
    read_at={}
    for v in ob:
        t=int(v[0]);serial=int(v[15])
        if serial<0:continue
        delivery=cap[serial];stamp=int(delivery[1])
        if stamp<0:continue
        require(delivery[0]==serial and delivery[3]<=t*1e6 and stamp%100==0 and
                delivery[4]==v[13]==c[stamp//50,3] and stamp<=t,'command interval')
        read_at.setdefault(stamp,t)
    return r,c[::2],pixels,read_at,int(cfg['reference'])


def mask(changed):
    core=changed[:,12:84].any(1)
    return hints(~changed[:,:12].any(1),core)|hints(~changed[:,84:].any(1),core)


def group(src):
    s=src['site']
    split='development' if s=='K610' else 'transfer'
    row,c,pixels,read_at,ref=load(src)
    start=(ref-3648+99)//100
    end=(ref+1440+99)//100
    donor=start-1
    # Frame 0 is a clock origin, the first transition ends at frame 1.
    shifted=np.any(pixels[1:]!=pixels[:-1],axis=(1,3))
    clean_hints=mask(shifted)
    extra=[dict(site=s,split=split,ms=int(c[i,0]),vote=int(c[i,3]),read_ms=read_at.get(int(c[i,0])))
           for i in np.flatnonzero(clean_hints)]
    require(all(start<=i<end for i in np.flatnonzero(c[:,3]==1)),s+' crossing bounds')
    require(not c[donor-4:donor+1,3].any() and donor>6,'missing negative')
    inputs=[columns(im) for im in pixels[start-5:end]]
    raw=[judge(x) for x in inputs]
    for i,v in enumerate(raw,start-5):
        check=diagnose(pixels[i])
        require(v[:3]==(check['raw'],check['vote'],check['offline']) and v[:2]==tuple(c[i,2:4]),s+' score mismatch')
    require(all(v.red==0 for v in raw[:5]),'donor carries target')
    times=c[start:end,0].tolist()
    baseline=[v.vote for v in raw[5:]]
    _,base=first(times,baseline,read_at)
    require(base is not None and len(times)==len(baseline),'no reference')
    alerts=sum(v==1 for v in baseline)
    records=[];events=[];focus=[]
    if s=='K610':
        require(c[c[:,3]==2,0].tolist()==TIMES,'reference frames')
        for ms in TIMES:
            i=ms//100
            now,prev=map(columns,(pixels[i],pixels[i-1]))
            require(judge(now).vote==2,'unknown')
            for side,width in BRANCHES:
                new=change(now,prev,side,width)
                v=judge(new)
                focus.append(dict(site=s,ms=ms,side=side,width=width,donor_ms=ms-100,
                    original=2,vote=v.vote,full=v.full,six_r=int(new[-12:,3].sum()),full_r=int(new[-12:,4].sum()),
                    image_sha256=sha256(pixels[i].tobytes()).hexdigest()))
    for side,width in BRANCHES:
        changes=shifted[start-3:end-1].copy()
        sl=slice(0,width) if side=='left' else slice(96-width,96)
        changes[2:,sl]=False
        flags=mask(changes)[3:]
        scores=[judge(change(x,inputs[4],side,width)) for x in inputs[5:]]
        require(len(flags)==len(times)==len(scores),'window')
        if not width:require(scores==raw[5:] and np.array_equal(flags,clean_hints[start:end]),'sham')
        if width==96:require(all(v==raw[4] for v in scores),'total freeze')
        nonzero,alarm=first(times,[v.vote for v in scores],read_at)
        warning=next((read_at[t] for t,h in zip(times,flags) if h and t in read_at),None)
        added=flags&~clean_hints[start:end]
        newly=next((read_at[t] for t,h in zip(times,added) if h and t in read_at),None)
        loss=hidden_miss=unknown=hidden=point=early=blind=new=0
        for j,(ms,v,orig,flag) in enumerate(zip(times,scores,raw[5:],flags,strict=True)):
            if orig.vote!=1:continue
            require(v.red<=orig.red,'created marker')
            lost=v.vote==0
            loss+=lost
            unknown+=v.vote==2
            hidden+=v.red==0
            hidden_miss+=lost and v.red==0
            point+=lost and bool(flag)
            arrived=read_at.get(ms)
            blind+=lost and arrived is not None
            new+=lost and arrived is not None and newly is not None and newly<=arrived
            early+=lost and arrived is not None and warning is not None and warning<=arrived
            if lost or v.vote==2:
                events.append(dict(site=s,split=split,side=side,width=width,ms=ms,read_ms=arrived,
                   red_original=orig.red,red_frozen=v.red,original=orig.vote,frozen=v.vote,full=v.full,
                   hint=int(flag),donor_ms=donor*100,frame_index=ms//50,
                   image_sha256=sha256(pixels[start+j].tobytes()).hexdigest()))
        entry=float(row['entry_ms']) if row['entry_ms'] else None
        records.append(dict(site=s,split=split,side=side,width=width,donor_ms=donor*100,
            first_ms=base,retained_ms=alarm,delay_ms=None if alarm is None else alarm-base,entry_ms=entry,
            lead_ms=None if alarm is None or entry is None else entry-alarm,nonzero_ms=nonzero,visible=alerts,lost=loss,
            unknown=unknown,hidden=hidden,missed_hidden=hidden_miss,hint_misses=point,
            consumed_lost=blind,prior_or_same_hint=early,hint_ms=warning,new_hint_ms=newly,new_on_time=new,body_checked=1,path_kind=row["kind"]))
    details=dict(site=s,split=split,rgb=src['rgb'],trace=src['trace'],async_sha=row['async_sha'],
                 design=src['design'],body=row['pose'],score=src['score'],front=len(c),base_alarms=alerts,
                 negative_frames=5,hinted=len(extra),extra_clear=sum(k['vote']==0 for k in extra),entry_ms=entry,
                 reference_ms=ref,first_ms=base,donor_ms=donor*100,donor_sha=sha256(pixels[donor].tobytes()).hexdigest())
    return records,events,focus,extra,[details]


def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def execute(output):
    cohort=roster()
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(group,cohort))
    tables=[[line for pack in results for line in pack[j]] for j in range(5)]
    rows,events,focus,hints_,sources=tables
    require(len(rows)==32*len(BRANCHES) and len(focus)==3*len(BRANCHES) and
            len(events)==sum(r['lost']+r['unknown'] for r in rows),'coverage')
    output.mkdir()
    for label,table in zip(('逐图','逐帧异常','同视角','原样提示','来源'),tables,strict=True):write(output/(label+'.csv'),table)
    from .texture_summary import summarize
    summarize(output,tables,WIDTHS,write)
    print('MATCH',*[len(t) for t in tables],flush=True)


if __name__=='__main__':execute(Path(sys.argv[1]))
