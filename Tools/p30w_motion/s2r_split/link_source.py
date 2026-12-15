"""Archived timing sources. Reads local byte streams only. No code from the recordings is executed."""
from pathlib import Path
import hashlib
import gzip
import json
import struct
import numpy as np
from s2r_camloop.boot_source import RAW,SETS,cameras
from s2r_transfer.sessions import match,SOURCES,require
from .link import shift

LAB=RAW.parent
NAME=SETS['D'][0]
D=RAW/NAME
OLD=LAB/'P30W_仿真训练'/NAME/'视觉/本台图像时序01'
INDEX=LAB/'P30W_动作整理'/NAME/'原始文件.sha256'
PIN='aa0ff3af66ee93fd07a69cd19cb79a4255336306ae1c8a901964a8a641f9211c'
OLD_PIN='c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6'
TOPICS={b'"latentos/imu"':'imu',b'"latentos/joint_state"':'state',b'"latentos/joint_command_mit"':'target'}

class Sources:
    def __init__(self):
        self.used={}
        self.lock={}
        for p,ref,base in [(INDEX,PIN,D),(OLD/'SHA256SUMS',OLD_PIN,OLD)]:
            self.lock[p]=ref
            for line in self.file(p).read_text().splitlines():
                digest,name=line.split('  ',1)
                self.lock[base/name]=digest

    def file(self,p):
        require(p.resolve()==p and p.is_file(),'file path')
        with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        if p in self.lock:require(self.lock[p]==h,str(p))
        elif p.is_relative_to(D) or p.is_relative_to(OLD):raise ValueError('unregistered '+str(p))
        self.used[str(p.relative_to(LAB))]=h
        return p

    def history(self,label):
        d=RAW/SETS[label][0]
        session=self.file(d/'session.json')
        require(match(label,json.loads(session.read_bytes())) and self.used[str(session.relative_to(LAB))]==SOURCES[label][2][0],'device')
        live=[r['host_mono_ns'] for r in map(json.loads,self.file(d/'events.jsonl').read_text().splitlines()) if r['event']=='transport_up']
        require(len(live)==(2 if label=='B' else 1),'epochs')
        items={v:([],[]) for v in TOPICS.values()}
        files=sorted((d/'raw').glob('*.jsonl.gz'))
        require(len(files)==(29 if label=='B' else 27),'shards')
        for p in files:
            with gzip.open(self.file(p)) as f:
                for line in f:
                    _,h,k,w=line.split(b',',3)
                    if k not in TOPICS or int(h)<live[-1]:continue
                    require(w.startswith(b'"4c4f4344'),'telemetry')
                    t=struct.unpack('<q',bytes.fromhex(w[35:51].decode()))[0]
                    a,b=items[TOPICS[k]]
                    a.append(t)
                    b.append(int(h))
        raw={k:(np.array(a),np.array(b)) for k,(a,b) in items.items()}
        require(all((np.diff(t)>0).all() and (np.diff(h)>=0).all() for t,h in raw.values()),'telemetry clocks')
        return raw

    def video(self,label,main):
        root=RAW/SETS[label][0]/'同步影像'
        # Uses locked session metadata, formats, boot ids, port labels and MJPG flags.
        streams=cameras(label)
        for fname in ['board_uvc.py','record_uvc.py']:self.file(root/'程序'/fname)
        frames={}
        for camera in ('video2','video0'):
            p=root/camera
            self.file(p/'events.jsonl')
            for f in sorted(p.glob('[0-9]*.jsonl')):
                for line,r in enumerate(map(json.loads,self.file(f).read_text().splitlines()),1):
                    key=camera,r['epoch']
                    fmt=streams[key]
                    v,q,rh,b=(r[x] for x in ('v4l2_mono_ns','board_dequeue_mono_ns','host_rx_mono_ns','board_unix_ns'))
                    require(r['v4l2_flags']==73729 and r['boot_id']==fmt['boot'] and 0<v<q,'driver')
                    anchors={k:shift(t,h,b,rh) for k,(t,h) in main.items()}
                    ready=all(x is not None for x in anchors.values())
                    stamp=min(rh-(q-v),b+min(anchors.values())) if ready else None
                    frames.setdefault(key,[]).append(dict(session=label,camera=camera,epoch=key[1],hz=fmt['hz'],
                        part=int(f.stem),line=line,seq=r['sequence'],boot=fmt['boot'],bytes=r['length_bytes'],
                        v=v,q=q,h=rh,board_ns=b,uncert=r['clock_uncertainty_ns'],s=stamp,
                        tx=rh-stamp-(q-v) if ready else None,**{k+'_shift':a for k,a in anchors.items()}))
        require(sum(len(a) for a in frames.values())==sum(len(v['frames']) for v in streams.values()),'video coverage')
        return frames

    def udp(self):
        root=D/'定向遥测实录'
        self.file(root/'接收.py')
        self.file(D/'定向遥测/board_tap.c')
        meta=json.loads(self.file(root/'session.json').read_bytes())
        require(meta['parent_capture_id']==SOURCES['D'][1] and meta['edge_struct']=='<BQQQQQQ'
                and meta['edge_fields']==['topic_index','sequence','board_send_realtime_ns','board_callback_monotonic_ns',
                  'host_kernel_realtime_ns','host_receive_realtime_ns','host_receive_monotonic_ns'],'UDP fields')
        a=np.fromfile(self.file(root/'接收边沿.bin'),dtype='u1,<i8,<i8,<i8,<i8,<i8,<i8')
        require(len(a)==457691 and all((np.diff(a[k])>0).all() for k in ('f3','f6')) and
                (a['f4']<=a['f5']).all() and (a['f4']>0).all(),'UDP clocks')
        return a

    def replay(self):
        return [list(map(json.loads,self.file(OLD/p).read_text().splitlines())) for p in ('frames.jsonl','full.jsonl','gpu.jsonl')]
