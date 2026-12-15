"""Hash-checked raw self-owned session C. Preserve mixed commands."""
import gzip,json
import numpy as np
from s2r_wheelhold.roll import lat,sim,MS,real,src,require,sha
from s2r_wheelhold.mitplant_math import order
from .steps import steps
NAMES=(*lat.NAMES,'右横移_003','前进_001','原地左旋_001','原地右旋_001')

def records():
    data,source=lat.load()
    digest=json.loads((lat.INDEX/'摘要.json').read_text())['source_sha256']
    root=lat.real_extra.ROOT/src.SOURCES['C'][0]
    extra={k:[] for k in src.FIELDS}
    for n in [181,182,184]:
        p=root/'raw'/f'{n:06d}.jsonl.gz'
        rel=str(p.relative_to(src.BASE))
        source[rel]=sha(p)
        require(digest[rel]==source[rel],rel)
        with gzip.open(p) as f:
            for line in f:
                _,_,topic,payload=json.loads(line)
                k=src.TOPICS[topic]
                extra[k].append(src.decode(k,bytes.fromhex(payload)))
    for k,v in extra.items():
        data[k]=tuple(np.concatenate((old,np.array(x))) for old,x in zip(data[k],zip(*v)))
        require((np.diff(data[k][0])>0).all(),'time reversal')
    rows={r['clip']:r for r in real.load_rows(lat.INDEX/'脉冲.csv') if r['clip'] in NAMES and r['pulse']=='1'}
    require(set(rows)==set(NAMES),'sample')
    template=sim.archive('CL2')[2]
    return [(rows[n],data,template) for n in NAMES],source

def extract(row,data,template):
    on,off=int(row['start_ns']),int(row['stop_ns'])
    key=row['clip']
    gaps={}
    r=dict(joint_names=src.NAMES)
    for k,stamp,name,limit in [('cmd','cmd_t','cmd',50),('target','raw_target_send_ns','raw_target',4),
                               ('state','send_ns','state',4),('imu','raw_imu_send_ns','raw_imu',10)]:
        t,v=data[k]
        try:ix=lat.span(t,on-5900*MS,off+1100*MS,limit*MS)
        except ValueError as e:raise ValueError((key,k,e)) from e
        r[stamp],r[name]=t[ix],v[ix]
        gaps[k]=float(np.max(np.diff(t[ix]))/MS)
    ct,c=r['cmd_t'],r['cmd']
    mt,m=r['raw_target_send_ns'],r['raw_target']
    r['q'],r['dq']=r['state'][:,:,0],r['state'][:,:,1]
    r['pose']=r['q'].copy()
    r['pose'][:,3::4]=r['dq'][:,3::4]
    # Forward contains the next pulse after the score interval. Keep it for the brake monitor tail only.
    (i,j),*rest=lat.pulses(c)
    require(not rest or (key=='前进_001' and ct[rest[0][0]]>off+290*MS),'overlap')
    require(i>0 and j<len(c) and ct[i]==on and ct[j]==off and lat.jumps(m)==0,'pulse, counter')
    require(np.count_nonzero((c[i:j,0]!=0)&(c[i:j,1]!=0))==int(row['xy_packets']),'mixture')
    begin=on-2620*MS
    t0=lat.real_extra.opening(mt,m,begin)[0]
    t=np.arange(lat.causal_grid(t0,begin),off+(440 if key=='前进_001' else 1000)*MS,20*MS)
    require(begin<=t[0]<begin+20*MS,'prefix')
    a=dict(t=t,names=template['names'],params=template['params'],cmd=dict(cmd=c,cmd_board_ns=ct))
    perm=order(r['joint_names'],a['names'])
    events=steps(mt,m[:,perm[-4:],:6],on,off)
    return key,on,off,r,a,perm,gaps,events

if __name__=='__main__':
    for job in records()[0]:
        try:
            k,on,off,r,a,perm,gaps,events=extract(*job)
            print(k,len(events),gaps,len(a['t']))
        except Exception as e:print(type(e),e)
