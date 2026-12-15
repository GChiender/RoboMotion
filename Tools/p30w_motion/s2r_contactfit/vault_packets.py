"""Read-only check of source records, both video sidecars, and SQL timing. No camera images exported."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,gzip,hashlib,io,json,re,sys
import numpy as np
if __package__:
    from .vault_time import Inputs,STATE,need,RUN,causal,stat,sha
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from vault_time import Inputs,STATE,need,RUN,causal,stat,sha


def causal_frame(board,received,imu_board,imu_received):
    return bool(imu_board<=board and imu_received<=received)


def codec():
    sdk=Path.home()/'.cache/p30-walk-capture/x86-debebd3dafed3d10aaba2ba9'
    sys.path.insert(0,str(sdk))
    try:import latentos.codec as c
    finally:sys.path.pop(0)
    need(Path(c.__file__).resolve().is_relative_to(sdk),'codec location')
    return {'latentos/imu':('imu',c.ImuData),'latentos/joint_state':('state',c.JointStateData),
            'latentos/joint_command_mit':('target',c.JointCommandMitData),
            'latentos/mc/se2_velocity_command':('cmd',c.Se2VelocityCommandData)}


def fields(x,k,axes):
    if k=='imu':
        body=[x.acceleration,x.angular_velocity,x.quaternion]
        need(all(b.send_time_ns==x.send_time_ns for b in body),'imu headers')
        return [getattr(b,c) for b,n in zip(body,('xyz','xyz','xyzw')) for c in n]
    if k=='cmd':return [x.x,x.y,x.yaw]
    cols=['position','velocity','effort']+(['motor_temp','pcb_temp','state_num','err_num','heart']
          if k=='state' else ['stiffness','damping','max_effort','heart'])
    need(x.joint_num==16 and list(x.joint_name)==axes,'joint order')
    return list(zip(*(getattr(x,c) for c in cols),strict=True))


def decode(inp,d,requests):
    kinds=codec()
    axes=d['joint_names'].tolist()
    columns={'state':np.stack([d[k] for k in STATE],axis=-1)}
    columns.update({k:d['raw_'+k] for k in ['imu','target','cmd']})
    clocks={k:np.column_stack([d[('' if k=='state' else 'raw_'+k+'_')+n]
        for n in ['send_ns','rx_ns','mono_ns']]) for k in columns}
    counts=Counter()
    reads={};matched=0;prior=-1
    keep=defaultdict(dict)
    for (file,line),v in requests.items():keep[file][line]=v
    raw=sorted(k[3:] for k in inp.files if re.fullmatch(r'原始/raw/\d{6}\.jsonl\.gz',k))
    direct=sorted(k for k in keep if k.startswith('定向遥测实录/'))
    need(len(raw)==27,'parent shards')
    for filename in raw+direct:
        primary=filename in raw
        idx=keep[filename]
        seen=Counter()
        values=defaultdict(list)
        with gzip.open(inp.at('原始/'+filename),'rb') as stream:
            for n,line in enumerate(stream,1):
                if not primary and n not in idx:continue
                rx,mono,topic,encoded=json.loads(line)
                k,cls=kinds[topic]
                buffer=io.BytesIO(bytes.fromhex(encoded))
                obj=cls.decode(buffer)
                need(not buffer.read(1) and obj.schema_version==cls.SCHEMA_VERSION,'packet')
                timestamp=obj.send_time_ns
                value=fields(obj,k,axes)
                if primary:
                    i=counts[k]+seen[k]
                    need(prior<=mono and tuple(clocks[k][i])==(timestamp,rx,mono),'clock ordering')
                    prior=mono
                    seen[k]+=1
                    values[k].append(value)
                if n in idx:
                    need(k=='imu' and idx[n]==timestamp,'index pointer')
                    reads[filename,n]=(timestamp,mono)
                    matched+=1
        for k,v in values.items():
            i=counts[k]
            need(np.array_equal(columns[k][i:i+len(v)],v),'raw payload '+k)
            counts[k]+=len(v)
    need(dict(counts)=={k:len(v) for k,v in columns.items()} and matched==len(requests),'coverage')
    print('raw compared',counts,len(direct),'direct shards with used frames',flush=True)
    return reads,dict(primary_shards=len(raw),selected_direct_shards=len(direct),
                      value_packets=counts,imu_pointers=matched)


def videos(inp):
    output={}
    media=sorted(k for k in inp.files if re.fullmatch(r'原始/同步影像/video[02]/\d{7}\.jsonl',k))
    for name in media:
        index=inp.at(name)
        relative=str(Path(name).with_suffix('.mjpg'))
        file=inp.at(relative)
        key=str(Path(relative).relative_to('原始/同步影像'))
        pos=0
        with file.open('rb') as data,index.open() as lines:
            for line in lines:
                item=json.loads(line)
                n=item['length_bytes']
                need(pos==item['offset_bytes'] and n>4 and item['jpeg_markers'],'offsets')
                data.seek(pos)
                need(data.read(2)==bytes.fromhex('ffd8'),'JPEG start')
                data.seek(pos+n-2)
                need(data.read(2)==bytes.fromhex('ffd9'),'JPEG end')
                pos+=n
                need(item['v4l2_mono_ns']+item['clock_offset_ns']==item['board_unix_ns'],'frame board time')
                k=key,item['sequence']
                need(k not in output,'duplicate frame')
                output[k]=item
        need(pos==file.stat().st_size,'unused bytes')
    print('video',len(media),'pairs',len(output),'verified frames',flush=True)
    return output,len(media)


def events(inp):
    data={}
    for batch in inp.batches('events'):
        for run,device,rx,ordinal,payload in batch:
            p=json.loads(payload)
            key=device,p['frame']
            need(run==RUN and key not in data,'event')
            data[key]=int(rx),p
    return data


def inspect(backup,raw,out):
    inp=Inputs(backup,raw)
    d=inp.data()
    with inp.at('索引/双路逐帧IMU索引.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    pointers={}
    for r in rows:
        k=r['raw_file'],int(r['line_1based'])
        s=int(r['imu_board_ns'])
        need(pointers.setdefault(k,s)==s,'double assignment')
    videos_index,shards=videos(inp)
    records=events(inp)
    need(len(videos_index)==len(records)==len(rows)==10602,'frame count')
    joined=[]
    for r in rows:
        device=r['camera']
        sequence=int(r['sequence'])
        file=r['mjpg_file']
        m=videos_index.pop((file,sequence))
        rx,p=records.pop((device,sequence))
        board=int(r['board_unix_ns']);imu=int(r['imu_board_ns'])
        key=r['raw_file'],int(r['line_1based'])
        need((rx,p['mono_ns'])==(m['host_rx_unix_ns'],m['host_rx_mono_ns']),'frame arrival')
        need(file==p['file'] and board==m['board_unix_ns']==int(p['board_ns'])
             and int(r['offset_bytes'])==m['offset_bytes']==p['offset']
             and int(r['length_bytes'])==m['length_bytes']==p['length'],'frame')
        need((p['raw_file'],p['line_1based'])==key and int(p['imu_ns'])==imu and p['imu_source']==r['source']
             and p['pair_status']==r['status'] and p['imu_minus_frame_ns']==int(r['imu_minus_frame_ns'])==imu-board,'event match')
        joined.append((device,board,p['mono_ns'],imu,key,r['source'],r['status']))
    print('SQL video events and frame index',len(joined),flush=True)
    reads,coverage=decode(inp,d,pointers)
    stats={}
    for device in ('video0','video2'):
        use=[a for a in joined if a[0]==device]
        board=np.array([a[1] for a in use],dtype=np.int64)
        recv=np.array([a[2] for a in use],dtype=np.int64)
        imu=np.array([a[3] for a in use],dtype=np.int64)
        irx=np.array([reads[a[4]][1] for a in use],dtype=np.int64)
        idx=causal(board,recv,d['raw_imu_send_ns'],d['raw_imu_mono_ns'],10_000_000)
        ok=idx>=0
        age=(board[ok]-d['raw_imu_send_ns'][idx[ok]])/1e6
        stats[device]=dict(n=len(use),late_board=int((imu>board).sum()),late_receive=int((irx>recv).sum()),
            causal_existing=sum(causal_frame(t,r,i,h) for t,r,i,h in zip(board,recv,imu,irx)),
            abs_pair_ms=stat(np.abs(imu-board)/1e6),parent_only_causal_ms=stat(age),
            unavailable_parent_10ms=int((~ok).sum()),sources=Counter(a[5] for a in use),
            statuses=Counter(a[6] for a in use))
    with out.open('x') as f:json.dump(dict(raw=coverage,video_pairs=shards,verified_files=len(inp.used),
        cameras=stats,source_plan_sha256=sha(inp.backup/'待传清单.json')),f,ensure_ascii=False,indent=2)


if __name__=='__main__':inspect(*(Path(a).absolute() for a in sys.argv[1:]))
