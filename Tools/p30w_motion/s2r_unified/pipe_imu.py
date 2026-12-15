"""Audit every recorded IMU receive timeout in the camera time interval."""
import gzip, json, struct
from s2r_camloop.boot_source import RAW, SETS
from s2r_recovery.budget_replay import D, ROOT
from s2r_newaisle.texture_run import digest, require
from .pipe import MS

PINS={'D':'e0446e695bbe833724f845aac6bf173ddc04c1912c4fa8b97705bfff4fa9d942',
      'C':'4f61de0269b0b8e2ca94a83f6441e3d7541d8197357fce39eaa5844cdaeb2bd4'}


def audit(name,faults):
    f=(D if name=='D' else ROOT/'clock')/'timing.json'
    require(digest(f)==PINS[name],'clock manifest')
    ids=[t for t,kind in faults if kind=='imu_rx']
    board={t for t,kind in faults if kind=='imu_board'}
    wanted=set(ids)
    extra=[]
    results=[]
    prev=None
    for rel,pin in sorted(json.loads(f.read_text())['hashes'].items()):
        if not rel.endswith('.jsonl.gz'):continue
        raw=RAW/SETS[name][0]/rel
        require(raw.resolve()==raw and digest(raw)==pin,'raw IMU manifest')
        with gzip.open(raw,'rb') as input_file:
            for i,line in enumerate(input_file,1):
                if b'"latentos/imu"' not in line:continue
                _,h,topic,payload=line.split(b',',3)
                if topic!=b'"latentos/imu"':continue
                rx=int(h)
                packet=bytes.fromhex(payload[1:-3].decode())
                t=struct.unpack_from('<q',packet,17)[0]
                val=struct.unpack_from('<bq3dbq3dbq4d',packet,25)
                require(t==val[1]==val[6]==val[11],'IMU stamp')
                sample=val[2:5]+val[7:10]+val[12:]
                if prev:
                    pt,pr,ps,shard,ln=prev
                    trigger=pr+20*MS+1
                    if trigger in wanted:
                        require(rx>=trigger,'trigger')
                    if trigger in wanted or rx in board:
                        if rx in board:require(t-pt>10*MS and trigger not in wanted,'independent events')
                        target=extra if rx in board else results
                        target.append(dict(session=name,kind='imu_board' if rx in board else 'imu_rx',at_ns=rx if rx in board else trigger,previous_file=shard,previous_line=ln,
                          file=raw.name,line=i,host_gap_ns=rx-pr,board_gap_ns=t-pt,
                          board_over_10ms=int(t-pt>10*MS),payload_changed=int(sample!=ps)))
                prev=t,rx,sample,raw.name,i
    require([r['at_ns'] for r in results]==ids,'all IMU timeouts')
    require({x['at_ns'] for x in extra}==board,'board gaps')
    return results+extra
