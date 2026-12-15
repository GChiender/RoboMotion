"""In-place reads only. No network, hardware interfaces, image decoding or model imports."""
from pathlib import Path
import json,gzip,struct,hashlib
from array import array
from io import BytesIO
import numpy as np
from s2r_camloop.boot_source import RAW,SETS,read,windows
from s2r_camloop.boot import select
from .link import require,M

PINS={
'C':('8901aeb1c38890661911baadf373f39c928405b5e8eab63ed9763a87b88d9701','370024ad68d9d61cf4c145fc6dae76de9af4799903fae4252e9696730cc6d8c1','32edd317eb9af18650361b3de58d3558813e6bc700c93ecc9a27ccef50198e4d'),
'S':('894dd9d99ffec0edcbe0667a9b02d2c42850ad68e8e9de0cd0b9dafa6dbd0be6','06cbb9193ea72555744db039ea82a92b1b10c53ca670b025edbdd9c4328332f7','1b140c2e665e8e9326075c7cbcdf92aa1de55642f6716f830ad17bcf7b32b57c'),
'P':('5d4f93142efbf714c9ded08997b7658dcc932f442a2cf9aba37c2d8ff79d7717','5f7f513cd36b53fde73375ffefc55c77d55d0fa3388cb04a2f27c3e51e3e5872','dd5f57ca50be03b7ff568b70f25dc957fa12bf11ff99c0fcebb2b2a0b75c1e90'),
'D':('98a88b8fa1fc37a8d478714a9777dc3024357385af1ddb02e477a0e4e3ea19bf','c0f3178baa493733f4515e94df11466dfd8b8ebaac8c04be01c601b47fc2169c','f8e88a1d3a2c7de833ee17820a6b5726425e2b16dd4f9a61905beb8705b89be7')}
BOARD='471680610e0d84e760b94104c247c7fb48dcec9cbeb7a8e41098baffb189c1b3'
HOST='fe9e19468ee02e7b012bd34f3d33d4aedfcaa1a075c181203d3f41dc26e8c289'
HOST_C='d7560bc59850200e51daaca82eb2384dbb7c22c0921363c79cac345cb90956ec'


def imu(label):
    root=RAW/SETS[label][0]
    pin,ev,session=PINS[label]
    meta=json.loads(read(root/'session.json',pin=session))
    require(meta['source_kind']=='real','record type')
    events=list(map(json.loads,read(root/'events.jsonl',pin=ev).splitlines()))
    bounds=[]
    start=None
    for e in events:
        if e['event']=='transport_up':
            require(start is None,'nested transport')
            start=e['host_mono_ns']
        elif e['event'] in ('transport_down','capture_stop') and start is not None:
            bounds.append((start,e['host_mono_ns']))
            start=None
    total=hashlib.sha256()
    t,h=array('q'),array('q')
    for path in sorted((root/'raw').glob('*.jsonl.gz')):
        data=read(path,h=total,root=root/'raw')
        with gzip.GzipFile(fileobj=BytesIO(data)) as f:
            for line in f:
                if b'"latentos/imu"' not in line:
                    continue
                _,rx,topic,packet=line.split(b',',3)
                require(topic==b'"latentos/imu"' and packet.startswith(b'"4c4f4344'),'IMU packet')
                # s2r_async.clock_wire reads the same signed little-endian send timestamp at byte 17.
                t.append(struct.unpack('<q',bytes.fromhex(packet[35:51].decode()))[0])
                h.append(int(rx))
    require(total.hexdigest()==pin,'IMU archive')
    stamps=np.column_stack((t,h))
    result=[]
    for lo,hi in bounds:
        group=stamps[(stamps[:,1]>=lo)&(stamps[:,1]<hi)]
        print('IMU',label,len(group),np.diff(group,axis=0).min(0),np.diff(group,axis=0).max(0),flush=True)
        require(len(group)>1 and np.all(np.diff(group[:,0])>0) and np.all(np.diff(group[:,1])>=0),'IMU order')
        result.append((lo,hi,group))
    require(sum(len(v) for _,_,v in result)==len(stamps),'unassigned telemetry')
    return result


def camera(label):
    folder,pin=SETS[label]
    root=RAW/folder/'同步影像'
    read(root/'程序/board_uvc.py',pin=BOARD)
    read(root/'程序/record_uvc.py',pin=HOST_C if label=='C' else HOST)
    total=hashlib.sha256()
    streams={}
    for cam,port in (('video2',4),('video0',3)):
        sub=root/cam
        by={}
        for path in sorted(sub.glob('[0-9]*.jsonl')):
            data=read(path,h=total,root=root)
            offset=0
            for q in map(json.loads,data.splitlines()):
                t=q['v4l2_mono_ns']
                require(t+q['clock_offset_ns']==q['board_unix_ns'] and q['v4l2_flags']==73729 and
                        q['jpeg_markers'] and q['offset_bytes']==offset and q['length_bytes']>0,'frame fields')
                offset+=q['length_bytes']
                by.setdefault((q['epoch'],q['boot_id']),[]).append((
                    q['sequence'],t,q['board_dequeue_mono_ns'],q['host_rx_mono_ns'],q['board_unix_ns'],
                    q['length_bytes'],q['host_rx_unix_ns'],q['clock_uncertainty_ns']))
            require(path.with_suffix('.mjpg').stat().st_size==offset,'payload length')
        events=read(sub/'events.jsonl',h=total,root=root)
        fmt={(r['epoch'],r['boot_id']):r for r in map(json.loads,events.splitlines()) if r['event']=='format'}
        require(set(fmt)==set(by),'format coverage')
        for (epoch,boot),rows in by.items():
            format=fmt[epoch,boot]
            require(f'/1-1.{port}/' in format['sysfs'] and format['node']==cam and
                    (format['width'],format['height'],format['fourcc'],format['fps_num'],format['fps_den'])
                    ==(1280,720,'MJPG',10,1),'format')
            frames=np.array(rows,dtype=np.int64)
            require((np.diff(frames[:,:5],axis=0)>0).all(),'order')
            streams.setdefault((epoch,boot),[]).append(frames)
    require(total.hexdigest()==pin,'metadata')
    return streams


def same_epoch(label,stream,anchors):
    info=windows()
    require(len(stream)==len(anchors),'transport coverage')
    for (epoch,boot),raw in sorted(stream.items()):
        name=label+str(epoch)
        lo,hi,telemetry=anchors[epoch-1]
        f,r=raw
        key=(label,boot,epoch)
        ix,_=select(f[:,:3],r[:,:3],key,key)
        seq,i,j=np.intersect1d(f[:,0],r[:,0],assume_unique=True,return_indices=True)
        data=np.stack((f[i],r[j]),axis=1)
        require(np.all(abs(data[:,1,1]-data[:,0,1])<40*M),'ambiguous pair')
        good=np.isin(seq,f[ix[:,0],0])
        require(good.sum()==dict(C1=130230,C2=1702,S1=1098,P1=1626,D1=5299)[name],'selection')
        masks=dict(full=np.ones(len(i),bool),regular=good)
        event=np.full(len(seq),'',dtype='U32')
        for text,status,a,b in info.get(name,[]):
            times=data[:,:,3 if name=='C1' else 4]
            hit=((a<=times)&(times<b)).all(1)
            event[hit]=text
            if status=='exported':
                masks.setdefault('exported',np.zeros(len(i),bool))[hit]=True
            if status=='command':
                masks[text]=hit
        if name=='D1':
            masks['D8-10']=masks['D8']|masks['D9']|masks['D10']
        yield name,data,(lo,hi,telemetry),masks,event,raw
