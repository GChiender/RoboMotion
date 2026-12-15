"""Pair board timestamps and raw packet identity. No interpolated time shifts."""
import sys,gzip,struct,json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from s2r_impulse.echo_source import pinned,BLOCKS
from s2r_transfer.sessions import sha,BASE,SOURCES,TOPICS,NAMES,decode,MS,require
from s2r_lighting.motion_run import PAD,PINS

def check(root):
    def read(stem):
        with (root/(stem+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    _,hashes,_=pinned()
    ref=json.loads((root/'来源.json').read_text())
    for path,h in ref['archive'].items():require(sha(BASE/path)==h,path)
    for path,h in ref['repo'].items():require(sha(Path(path))==h,path)
    events=read('事件')
    pos={k:defaultdict(dict) for k in ['state','imu','target']}
    for stem,k in [('命令','target'),('关节','state'),('惯导','imu')]:
        for x in read(stem):
            if x.get('arm','real')=='real':
                pos[k][x['clip']][int(x['ns'])]=x
    raw=defaultdict(dict)
    paths={str(PAD.relative_to(BASE)):PINS[PAD]}
    require(sha(PAD)==PINS[PAD],'D pad')
    for s in PAD.read_text().splitlines():
        row=json.loads(s)
        t,x=decode('cmd',bytes.fromhex(row['raw']))
        require(t==row['board'] and row['source']=='gamepad','pad clock')
        raw['pad'][t]=x
    for source in ('C','D'):
        windows=[(int(e['off'])-100*MS,int(e['brake'])+160*MS) for e in events if e['session']==source]
        for n in BLOCKS[source]:
            rel=f'P30W_运动采集/{SOURCES[source][0]}/raw/{n:06d}.jsonl.gz'
            p=BASE/rel
            require(sha(p)==hashes[rel],rel)
            paths[rel]=hashes[rel]
            with gzip.open(p) as f:
                for i,line in enumerate(f,1):
                    _,host,topic,payload=json.loads(line);k=TOPICS[topic]
                    t=struct.unpack_from('<q',bytes.fromhex(payload[:50]),17)[0]
                    if not any(a<=t<=b for a,b in windows):continue
                    stamp,v=decode(k,bytes.fromhex(payload))
                    require(stamp==t and t not in raw[k],'duplicates')
                    raw[k][t]=(v,host,n,i)
    checks=[]
    for e in events:
        name=e['clip'];off=int(e['off']);b=int(e['brake'])
        require(not any(raw['cmd'][off][0]) and any(raw['cmd'][int(e['previous_cmd'])][0]),'command')
        if e['pad_off']:require(not any(raw['pad'][int(e['pad_off'])]) and any(raw['pad'][int(e['pad_previous'])]),'gamepad')
        for k in ('state','imu','target','cmd'):
            first=off-50*MS if k in ('target','cmd') else b
            stamps=[t for t in raw[k] if first<=t<b+150*MS]
            require(stamps==sorted(stamps) and len(stamps)>=3,k)
            if k!='cmd':require(stamps==list(pos[k][name]),k)
            for t in stamps:
                x=raw[k][t][0]
                if k=='cmd':
                    if t>=off:require(not any(x),'relaunch')
                    continue
                r=pos[k][name][t]
                if k=='state':
                    require((x[:,5]==4096).all() and not x[:,6].any(),'fault')
                    require(all(float(r[axis])==x[j,int(j%4==3)] for j,axis in enumerate(NAMES)),k)
                if k=='imu':
                    require(all(float(r[a])==v for a,v in zip(('wx','wy','wz','qx','qy','qz','qw'),x[3:],strict=True)),k)
                if k=='target':
                    require(all(float(r['real_'+axis[:2]+'_'+key])==v[idx]
                          for axis,v in zip(NAMES[3::4],x[3::4],strict=True) for idx,key in ((1,'dq'),(4,'kd'))),k)
                    require([float(r['se2_'+a]) for a in 'xyw']==list(raw['cmd'][int(r['cmd_ns'])][0]),'command')
            gap=np.diff([raw[k][t][1] for t in stamps])/MS
            _,_,n,i=raw[k][stamps[0]];_,_,n1,i1=raw[k][stamps[-1]]
            checks.append(dict(clip=name,stream=k,count=len(stamps),first=stamps[0],last=stamps[-1],
             first_file=n,line_start=i,last_file=n1,line_end=i1,host_gap_ms=max(gap),host_reverse=sum(gap<0),
             host_late=sum(gap>(50 if k=='cmd' else 20)),board_gap_ms=np.diff(stamps).max()/MS))
    return checks,paths

if __name__=='__main__':
    root=Path(sys.argv[1])
    data,paths=check(root)
    target=Path(sys.argv[2])
    with (target/'原包核对.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    with (target/'原包来源.json').open('x') as f:json.dump(paths,f,ensure_ascii=False,indent=2)
    print('verified',len(data),sum(x['count'] for x in data))
