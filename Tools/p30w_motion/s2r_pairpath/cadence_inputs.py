"""Frozen replay sources and independently captured packets on the same board clock."""
import struct,gzip,json
import numpy as np
from s2r_crossdepth import phase_run as prior
from .cadence_scan import src,lat,root,sha,require
from .cadence import MS

def read(files,start,stop,manifest):
    rows={k:[] for k in src.FIELDS}
    for path in files:
        manifest[str(path.relative_to(src.BASE))]=sha(path)
        with gzip.open(path) as f:
            for line in f:
                _,_,topic,s=json.loads(line)
                raw=bytes.fromhex(s)
                t=struct.unpack_from('<q',raw,17)[0]
                if start<=t<stop:
                    k=src.TOPICS[topic]
                    rows[k].append((t,raw))
    return rows

def decoded(rows):
    result={}
    for k,v in rows.items():
        if not v:continue
        t,m=map(np.array,zip(*(src.decode(k,b) for _,b in v)))
        require((np.diff(t)>0).all(),k)
        result[k]=(t,m)
    return result

def coverage(path,start,stop):
    files=sorted(path.glob('*.jsonl.gz'))
    def index(t):
        lo,hi=0,len(files)
        while hi-lo>1:
            i=(lo+hi)//2
            with gzip.open(files[i]) as f:
                msg=bytes.fromhex(json.loads(f.readline())[3])
            if struct.unpack_from('<q',msg,17)[0]<=t:lo=i
            else:hi=i
        return lo
    return files[index(start):index(stop)+1]

def compare(session,start,stop,manifest):
    data=[]
    for key in ('raw','定向遥测实录/raw'):
        data.append(read(coverage(root(session)/key,start,stop),start,stop,manifest))
    return data

def pad(manifest,r):
    path=root('D')/'速度控制权/候选速度原包.jsonl'
    rel=str(path.relative_to(src.BASE))
    manifest[rel]=sha(path)
    require(manifest[rel]=='1e7c41a6bdf4809a0566eaff460944f881bc0da85b362194dacfbac18dd94e44','pad')
    rows=[]
    for line in path.read_text().splitlines():
        a=json.loads(line)
        t,x=src.decode('cmd',bytes.fromhex(a['raw']))
        require(a['source']=='gamepad' and t==a['board'] and x==(a['x'],a['y'],a['yaw']),'pad stream')
        rows.append((t,x))
    times,vals=map(np.array,zip(*rows))
    idx=times.searchsorted(r['pad_t'])
    require(np.all((np.diff(times)>0)) and np.array_equal(times[idx],r['pad_t']) and
            np.array_equal(vals[idx],r['pad']),'pad clock')

def extra(name,template,manifest):
    early=name=='C448'
    ids=(448,449) if early else (632,633,634)
    files=[root('C')/'raw'/f'{i:06d}.jsonl.gz' for i in ids]
    d=decoded(read(files,0,2**63-1,manifest))
    ct,u=d['cmd']
    i,j=lat.pulses(u)[0]
    on,off=int(ct[i]),int(ct[j])
    require(on==(1797050895609334206 if early else 1797054587529338716),'pulse')
    r=dict(joint_names=src.NAMES)
    for k,tk,f in [('state','send_ns','state'),('target','raw_target_send_ns','raw_target'),
                   ('imu','raw_imu_send_ns','raw_imu'),('cmd','cmd_t','cmd')]:
        t,x=d[k]
        sel=(t>=on-5900*MS)&(t<=off+1500*MS)
        r[tk],r[f]=t[sel],x[sel]
    r['q']=r['state'][:,:,0]
    r['dq']=r['state'][:,:,1]
    r['pose']=r['q'].copy()
    r['pose'][:,3::4]=r['dq'][:,3::4]
    left=on-2620*MS
    mt,m=r['raw_target_send_ns'],r['raw_target']
    if not early:
        require(np.diff(mt[mt<left]).max()>4*MS,"C633 support changed")
        return name,on,off,r,None
    phase=lat.real_extra.opening(mt,m,left)[0]
    grid=np.arange(lat.causal_grid(phase,left),off+1000*MS,20*MS)
    a=dict(t=grid,names=template['names'],params=template['params'],cmd=dict(cmd=r['cmd'],cmd_board_ns=r['cmd_t']))
    require(np.diff(r['cmd_t']).max()<50*MS and np.diff(mt).max()<4*MS and not lat.jumps(m),'command gap')
    for tk,limit in [('raw_imu_send_ns',10),('send_ns',4)]:
        t=r[tk]
        require(np.diff(t[t<grid[0]]).max()<=limit*MS and np.diff(t[t>on-500*MS]).max()<=limit*MS,'support')
    return name,on,off,r,a

def supplemental(manifest):
    jobs=prior.records()[0]
    old=[prior.extract(*j)[:5] for j in jobs if '原地' in j[0]['clip']]
    return [*old,*[extra(k,old[0][4],manifest) for k in ('C448','C633')]]
