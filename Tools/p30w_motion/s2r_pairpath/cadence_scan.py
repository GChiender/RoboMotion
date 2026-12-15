"""Full A–D raw stream scan. Bound memory by decoding small batches."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip,hashlib,json,sys
import numpy as np
from s2r_driveclock.recording import src,lat
from s2r_crossdepth.phase_run import require,sha,output
from .cadence import MS,extract,paired,streaks

def root(k):return lat.real_extra.ROOT/src.SOURCES[k][0]

def read(path):
    raw=path.read_bytes()
    entries=[]
    for line in gzip.decompress(raw).splitlines():
        if b'"latentos/imu"' in line:
            _,_,topic,payload=json.loads(line)
            require(topic=='latentos/imu','stream')
            entries.append(src.decode('imu',bytes.fromhex(payload)))
    if not entries:raise ValueError(path.name)
    t,v=map(np.array,zip(*entries))
    return t,v,hashlib.sha256(raw).hexdigest()

def group(k,seq,pool):
    r=root(k)
    require(sha(r/'session.json')==src.SOURCES[k][2][0],'session')
    files=sorted((r/'raw').glob('*.jsonl.gz'))
    require([p.name for p in files]==[f'{i:06d}.jsonl.gz' for i in range(1,len(files)+1)],'chunks')
    streams=[]
    h=hashlib.sha256()
    for p,(t,v,dig) in zip(files,pool.map(read,files),strict=True):
        h.update((p.name+' '+dig+'\n').encode('ascii'))
        if int(p.name[:6]) in src.SOURCES[k][2]:
            require(dig==src.SOURCES[k][2][int(p.name[:6])],'source hash')
        streams.append((t,v))
    events=[]
    count=dict(packets=0,early=0,late=0,reversed=0,spin=0,near25=0,near75=0,flags=0,
               pairs=0,asc=0,desc=0,slow_candidates=0,slow_confirm=0,slow_extra=0)
    prev=None
    for n,(t,v) in enumerate(streams):
        count['packets']+=len(t)
        begin=0
        if prev is not None:
            oldt,oldv=prev
            begin=len(oldt)-1
            t=np.r_[oldt,t]
            v=np.vstack((oldv,v))
        prev=t[-3:],v[-3:]
        s=extract(t,v)
        part=slice(begin,None)
        f=s['flag']
        slow=s['slow']
        confirmed=streaks(slow)
        pair=paired(s)
        for name,mask in {'early':s['dt']<4,'late':s['dt']>6,'reversed':s['dt']<=0,
                'spin':s['good']&(abs(s['w'])>=.4),'near25':f<0,'near75':f>0,'flags':f!=0,
                'pairs':pair,'asc':(f!=0)&(s['w']>0),'desc':(f!=0)&(s['w']<0),
                'slow_candidates':slow!=0,'slow_confirm':confirmed,
                'slow_extra':confirmed&~streaks(f)}.items():
            count[name]+=int(mask[part].sum())
        for i in np.flatnonzero(((f!=0)|confirmed)[part])+begin:
            events.append(dict(session=k,chunk=n+1,start_ns=int(t[i]),end_ns=int(t[i+1]),
                 dt_ms=float(s['dt'][i]),equiv_ms=float(s['eq'][i]),gyro_z=float(s['w'][i]),
                 z_rad=float(s['z'][i]),flag=int(f[i]),pair=int(pair[i]),slow_alternating=int(confirmed[i])))
    info=dict(session=k,files=len(files),session_sha=sha(r/'session.json'),file_digest=h.hexdigest(),
              first=int(streams[0][0][0]),last=int(streams[-1][0][-1]),**count)
    return info,events

def run(dest):
    groups=[]
    events=[]
    with ProcessPoolExecutor(3) as pool:
        for k in 'ABDC':
            row,e=group(k,len(groups),pool)
            groups.append(row)
            events.extend(e)
            print(k,row['packets'],row['flags'],row['pairs'],row['slow_extra'],flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    output(dest,'全场',sorted(groups,key=lambda x:x['session']))
    output(dest,'异相',sorted(events,key=lambda x:(x['session'],x['end_ns'])))

if __name__=='__main__':run(Path(sys.argv[1]))
