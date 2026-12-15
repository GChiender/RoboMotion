"""Map frozen V10 outputs to original JPEG, driver and board times and causal robot data."""
from pathlib import Path
import json,sys,gzip,hashlib,io,bisect,runpy,collections
from functools import lru_cache
import numpy as np
MS=1_000_000
SESSION='步控_20261212T022002_376950376Z'
BENCH='1f8fe009b0155ada41369f4e52b8e0ac8c6f3b7a79da1be822cde4eff60a24b7'
PRED='770a5280a47728896a92acd5faa66914a4d067e015c7a9a8ad3892246bdf2b38'
URDF='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
SENSORS={'imu':10,'state':4,'target':4}

def require(ok):
    if not ok:raise ValueError('source or clock invariant')

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def combine(number,frames,compute):
    require(len(frames) in (1,2) and np.isfinite(compute) and compute>0)
    if len(frames)==2:
        a,b=frames
        require(a['camera']=='video0' and b['camera']=='video2' and a['boot']==b['boot']
            and abs(a['v4l2_ns']-b['v4l2_ns'])<=50*MS)
    return dict(batch=number,paired=len(frames)==2,boot=frames[0]['boot'],compute_ms=compute,
        board_ns=max(f['board_ns'] for f in frames),host_ns=max(f['host_ns'] for f in frames),frames=frames)

def index(board,host,frame,received,age):
    j=bisect.bisect_right(board,frame)-1
    if j<0:return None,'uncovered'
    i=min(j,bisect.bisect_right(host,received)-1)
    if i<0:return None,'late'
    if i+1>=len(board):return None,'uncovered'
    if board[i+1]-board[i]>age or frame-board[i]>age:return None,'gap'
    return i,'ok'

def scan(w):
    r=w/'实验/P30W_运动采集'/SESSION
    v=w/'实验/P30W双RGB_20261211/v10'
    s=json.loads((r/'session.json').read_text())
    require(s['device']=='P30W-C0-HW0D3' and s['urdf_sha256']==URDF and s['source_kind']=='real')
    require(json.loads((v.parent/'protocol.json').read_text())['session']==SESSION)
    p=v/'predictions.jsonl.gz'
    b=v/'bench_V10_cpu_full.json'
    benchmark=json.loads(b.read_text())
    require(digest(b)==BENCH and digest(p)==PRED and not benchmark['diff'])
    with gzip.open(p) as f:preds=list(map(json.loads,f))
    boots={};prev={};findex=0;batches=[]
    hashes={str(a.relative_to(w)):digest(a) for a in (b,p,r/'session.json',r/'capture.json',r/'events.jsonl',v.parent/'protocol.json')}
    @lru_cache(None)
    def records(path):
        hashes[str(path.relative_to(w))]=digest(path)
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for j,row in enumerate(benchmark['rows']):
        frames=[]
        for cam,n,i in row['keys']:
            x=preds[findex]
            require([x['camera'],x['segment'],x['idx']]==[cam,n,i] and cam in ('video0','video2'))
            file=r/'同步影像'/cam/f'{n:07d}.jsonl'
            z=records(file)[i]
            require(z['sequence']==x['sequence'] and z['boot_id']==x['boot_id'] and z['v4l2_mono_ns']/1e9==x['pts'])
            require(z['board_unix_ns']==z['v4l2_mono_ns']+z['clock_offset_ns'] and z['clock_uncertainty_ns']<=MS)
            with file.with_suffix('.mjpg').open('rb') as f:
                f.seek(z['offset_bytes']);image=f.read(z['length_bytes'])
            require(len(image)==z['length_bytes'] and hashlib.sha256(image).hexdigest()==x['sha256'])
            boot=boots.setdefault(z['boot_id'],len(boots))
            rec=dict(camera=cam,segment=n,idx=i,sequence=z['sequence'],boot=boot,host_ns=z['host_rx_mono_ns'],
                v4l2_ns=z['v4l2_mono_ns'],board_ns=z['board_unix_ns'],sha256=x['sha256'],row=findex,
                dequeue_age_ns=z['board_dequeue_mono_ns']-z['v4l2_mono_ns'],uncertainty_ns=z['clock_uncertainty_ns'])
            last=prev.get(cam)
            same=last and last['boot']==boot
            if same:require(last['v4l2_ns']<rec['v4l2_ns'] and last['host_ns']<rec['host_ns'])
            rec['step_ns']=rec['v4l2_ns']-last['v4l2_ns'] if same else None
            rec['sequence_delta']=rec['sequence']-last['sequence'] if same else None
            rec['break_before']=not same or rec['sequence_delta']!=1 or rec['step_ns']>150*MS
            prev[cam]=rec
            frames.append(rec);findex+=1
        require(row['target']==(len(frames)==2) and abs(row['ms']-1000*(row['t1']-row['t0']))<.00001)
        batches.append(combine(j,frames,row['ms']))
    require(findex==len(preds)==4222 and len(boots)==2 and len(batches)==2112)
    return batches,hashes

def raw_rows(w,batches,hashes):
    r=w/'实验/P30W_运动采集'/SESSION
    events=[json.loads(x) for x in (r/'events.jsonl').read_text().splitlines()]
    ups=[e['host_mono_ns'] for e in events if e['event']=='transport_up']
    downs=[e['host_mono_ns'] for e in events if e['event']=='transport_down']
    require(len(ups)==len(downs)==2 and ups[0]<downs[0]<ups[1]<downs[1])
    sources=sorted((r/'raw').glob('*.jsonl.gz'))
    require(len(sources)==json.loads((r/'capture.json').read_text())['closed_segments']==664)
    marks=[]
    for f in sources:
        with gzip.open(f) as stream:marks.append(json.loads(stream.readline())[1])
    require(all(a<b for a,b in zip(marks,marks[1:])))
    wanted=set()
    for b in batches:
        for f in b['frames']:
            t=f['host_ns']
            for edge in (t-2_000*MS,t,t+500*MS):
                wanted.add(bisect.bisect_right(marks,edge)-1)
    telemetry={k:[[],[]] for k in SENSORS}
    decoder=runpy.run_path(str(w/'Tools/p30w_motion/prepare.py'))
    meta={}
    for n in sorted(wanted):
        path=sources[n]
        hashes[str(path.relative_to(w))]=digest(path)
        with gzip.open(path) as stream:
            for line,buf in enumerate(stream,1):
                a,h,key,body=buf.split(b',',3)
                topic=key[1:-1].decode()
                k=decoder['TOPICS'].get(topic)
                if k not in telemetry:continue
                h=int(h);boot=bisect.bisect_right(ups,h)-1
                require(boot>=0 and h<downs[boot])
                send=int.from_bytes(bytes.fromhex(body[35:51].decode()),'little')
                telemetry[k][boot].append((send,h,n+1,line))
    return telemetry,decoder

def join(w,batches,hashes):
    raw,dec=raw_rows(w,batches,hashes)
    frames=[f for b in batches for f in b['frames']]
    lookup=collections.defaultdict(dict); out={}
    for k,boots in raw.items():
        for boot,rows in enumerate(boots):
            b,h,n,l=zip(*rows)
            require(all(x<y for x,y in zip(b,b[1:])) and all(x<=y for x,y in zip(h,h[1:])))
            for f in frames:
                if boot!=f['boot']:continue
                i,status=index(b,h,f['board_ns'],f['host_ns'],SENSORS[k]*MS)
                if i is not None and f['host_ns']-h[i]>2_000*MS:i,status=None,'host_ambiguous'
                f[k+'_status']=status;f[k+'_ns']=None;f[k+'_host_ns']=None
                if i is None:continue
                f[k+'_ns']=b[i];f[k+'_host_ns']=h[i]
                f[k+'_bracket_ns']=b[i+1]-b[i];f[k+'_host_jitter']=h[i+1]-h[i]>20*MS
                f[k+'_src']=[n[i],l[i]]
                lookup[n[i]][l[i]]=(k,b[i],h[i])
    for n,lines in sorted(lookup.items()):
        file=w/'实验/P30W_运动采集'/SESSION/'raw'/f'{n:06}.jsonl.gz'
        with gzip.open(file) as stream:
            for i,data in enumerate(stream,1):
                if i not in lines:continue
                _,h,topic,body=json.loads(data)
                bio=io.BytesIO(bytes.fromhex(body))
                msg=dec['TYPES'][topic].decode(bio)
                k=dec['TOPICS'][topic]
                require(not bio.read() and msg.schema_version==msg.SCHEMA_VERSION and (k,msg.send_time_ns,h)==lines[i])
                if k=='imu':
                    require(all(v.send_time_ns==msg.send_time_ns for v in (msg.acceleration,msg.angular_velocity,msg.quaternion)))
                out[n,i]=dec['values'](k,dec['plain'](msg))
    result=dict(joint_names=np.array(dec['NAMES']),state_fields=np.array(dec['STATE']),target_fields=np.array(dec['TARGET']),
        imu_fields=np.array('ax ay az wx wy wz qx qy qz qw'.split()),frame_ns=np.array([f['board_ns'] for f in frames]))
    for k in SENSORS:
        keys=[tuple(f.get(k+'_src',())) for f in frames]
        valid=np.array([bool(x) for x in keys]);result[k+'_valid']=valid
        values=np.array([out[x] for x in keys if x])
        require(np.isfinite(values).all())
        result[k]=np.full((len(frames),*values.shape[1:]),np.nan)
        result[k][valid]=values
        result[k+'_ns']=np.array([f[k+'_ns'] or -1 for f in frames])
    return result

def run(w,folder):
    batches,hashes=scan(w)
    measurements=join(w,batches,hashes)
    frames=[f for b in batches for f in b['frames']]
    result={'session':SESSION,'capture_id':'2de55b108fce4a01a1c92836c11f00aa','device':'P30W-C0-HW0D3','urdf_sha256':URDF,
        'frames':len(frames),'pairs':sum(x['paired'] for x in batches),'singletons':[x['batch'] for x in batches if not x['paired']],
        'breaks':dict(collections.Counter(f['camera'] for f in frames if f['break_before'])),
        'source_sha256':hashes,'clocks_sha256':digest(Path(__file__))}
    for k in SENSORS:
        valid=measurements[k+'_valid']
        result[k]=dict(status=dict(collections.Counter(f[k+'_status'] for f in frames)),
            jitter=sum(f.get(k+'_host_jitter',False) for f in frames),
            age_ms=np.percentile((measurements['frame_ns']-measurements[k+'_ns'])[valid]/MS,[0,50,95,100]).tolist())
    result['all']=sum(all(f[k+'_ns'] is not None for k in SENSORS) for f in frames)
    result['paired_all']=sum(b['paired'] and all(f[k+'_ns'] is not None for k in SENSORS for f in b['frames']) for b in batches)
    folder.mkdir(parents=True)
    with (folder/'pairs.jsonl').open('x') as f:
        for b in batches:f.write(json.dumps(b,allow_nan=False,separators=(',',':'))+'\n')
    with (folder/'telemetry.npz').open('xb') as f:np.savez_compressed(f,**measurements)
    result['outputs']={p.name:digest(p) for p in folder.iterdir()}
    with (folder/'summary.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print({k:v for k,v in result.items() if k!='source_sha256'})

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
