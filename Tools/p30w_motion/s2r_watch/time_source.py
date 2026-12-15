"""Validate original logs and recover the original telemetry-based camera stamp."""
from pathlib import Path
import hashlib,json,gzip,struct,sys
import numpy as np
from s2r_blind.clock_shift import MANIFEST
from s2r_jointloop import camera_clock as cc,camera_run as cam
from s2r_recovery import budget_replay as old
from s2r_recovery.budget_replay import digest,require,save
from s2r_rgb.fresh import SOURCE,RAW
from s2r_transfer import sessions

FIELDS=['topic_index','sequence','board_send_realtime_ns','board_callback_monotonic_ns',
    'host_kernel_realtime_ns','host_receive_realtime_ns','host_receive_monotonic_ns']
NAMES=('imu','state','target')
META='定向遥测实录/'
PINS={Path(cc.__file__):'954831f04b86dfa5cea769b1a2b263bea8847fbe8a0a9b7ebe92aa57b84debb7',
      Path(cam.__file__):'cbdda237ac6c9e837c2b9d0be44dda619bacdf1d523d719e02ca95edf61e52b3',
      Path(__file__).parents[1]/'capture.py':'b26f050cb14aad7a6c3483d995efcb1739ae466e1dd5782c9fcb33d93853ff6b',
      RAW/'原始文件.sha256':MANIFEST,
      **{p:h for p,h in old.HASH.items() if p.parent==old.D}}
PINS.update({Path(__file__).parents[3]/'unit_tests/task_p30w_s2r_blind/clock/正式'/f:h for f,h in [
 ('容限.csv','5c8f84176b859810af39080541cd2dba4671374c314793f2cde88b7232ef7459'),
 ('整场.csv','59bdd0e5edb28cf9e976406efd8474b3218ddd5527f68b0aece7dbb93cb3c863')]})

def read():
    cam.offline()
    for p,s in PINS.items():require(digest(p)==s,'reference '+p.name)
    manifest={r[68:]:r[:64] for r in (RAW/'原始文件.sha256').read_text().splitlines()}
    files={}
    def file(key):
        p=SOURCE/key
        require(digest(p)==manifest[key],'raw '+key)
        files[key]=manifest[key]
        return p
    for key in ('同步影像/程序/board_uvc.py','同步影像/程序/record_uvc.py','定向遥测/board_tap.c',
                META+'接收.py','events.jsonl',META+'events.jsonl','同步影像/video0/events.jsonl',
                '同步影像/video2/events.jsonl'):file(key)
    meta=json.loads(file(META+'session.json').read_text())
    require(meta['edge_fields']==FIELDS and meta['edge_struct']=='<BQQQQQQ' and
            [sessions.TOPICS[v] for v in meta['topic_order']]==list(NAMES),'format')
    require(sessions.match('D27',json.loads(file('session.json').read_text())) and
            meta['parent_capture_id']==sessions.SOURCES['D'][1],'device')
    edges=np.fromfile(file(META+'接收边沿.bin'),dtype='u1,<i8,<i8,<i8,<i8,<i8,<i8')
    require(len(edges)==457691,'directed size')
    raw=[[]for k in NAMES]; seen=0
    def packets(folder,n):
        for part in range(1,n+1):
            p=file(folder+'raw/%06d.jsonl.gz'%part)
            with gzip.open(p) as src:
                for ix,line in enumerate(src,1):
                    wall,rx,topic,wire=line.split(b',',3)
                    name=cc.TOPICS.get(topic[1:-1])
                    if name is None:
                        require(not folder,'directed topic')
                        continue
                    body=bytes.fromhex(wire.rstrip()[1:-2].decode('ascii'))
                    ts=struct.unpack_from('<q',body,17)[0]
                    require(struct.unpack_from('<4sBBHQb',body)==(b'LOCD',1,0,0,sessions.SCHEMA[name],1),'wire')
                    yield NAMES.index(name),ts,int(wall[1:]),int(rx),hashlib.sha256(body).digest(),part,ix
    for i,t,wall,rx,h,p,j in packets('',27):
        raw[i].append((t,rx,p,j,wall,h))
    matched=[[]for k in NAMES]
    ptr=[0]*3
    for i,t,wall,rx,h,_,_ in packets(META,77):
        edge=edges[seen]
        require((i,t,wall,rx)==tuple(edge[j]for j in (0,2,5,6)),'edge to wire')
        seen+=1
        v=raw[i]
        while ptr[i]<len(v) and v[ptr[i]][0]<t:ptr[i]+=1
        mother=None
        if ptr[i]<len(v) and v[ptr[i]][0]==t:
            require(v[ptr[i]][5]==h,'cross-path payload')
            mother=v[ptr[i]][1]
        matched[i].append((edge[1],t,edge[3],edge[4],wall,rx,mother or 0))
    require(seen==len(edges),'empty directed data')
    streams={};paths={}
    for i,k in enumerate(NAMES):
        v=list(zip(*raw[i]))
        require(all(b>a for a,b in zip(v[0],v[0][1:])) and all(b>=a for a,b in zip(v[1],v[1][1:])),'mother sequence')
        streams[k]=v[:4]
        q=np.array(matched[i],dtype='i8').T
        require(np.all(np.diff(q[:6],axis=1)>0) and np.all(np.diff(q[0])==1) and np.all(q[4]>=q[3]),'directed sequence')
        paths[k]=q
        print(k,'primary',len(v[0]),'directed',len(q[0]),'sha matches',np.count_nonzero(q[6]),flush=True)
    del raw,matched
    rows,frames,faults,terminal=old.load('D')
    pairs,images=cam.batches()
    files.update({k[2:]:h for k,h in images.items()})
    for i,pair in enumerate(pairs):
        for j,v in enumerate(pair):
            item=cc.calibrate(v,streams)
            require({**item,'sha256':frames[2*i+j]['sha256']}==frames[2*i+j],'original calibration')
    require(set(images)=={'./同步影像/%s/%07d.%s'%(cam_name,k,ext)for cam_name in ('video0','video2')
             for k in range(1,10)for ext in ('jsonl','mjpg')},'camera coverage')
    print('calibrated',len(frames),'sources',len(files),flush=True)
    return rows,frames,faults,streams,paths,files
if __name__=='__main__':read()
