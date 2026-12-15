"""Read original camera metadata and action boundaries, without opening image payloads."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from .boot import require,MS

RAW=(Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集')
SETS={
 'B':('步控_20261212T020144_818778464Z','f2c4f6e9732d9b92ef7504a3c6771e062aedc525cf04a716d8eb748853c84009'),
 'C':('步控_20261212T022002_376950376Z','f27aaabd0abcd62749d9099db8b42d00a20bc2c3f0b40b6878bf3aeb8bf99a5d'),
 'S':('静态双摄_20261212T092827Z','24c259e7d736a00b58781cd1ffad3ea5e0bc370e721804dc250e4a1bf0943d51'),
 'P':('三圈前检_20261212T095912Z','f1ee8cc9173d67fe06397832ffbb29110df1d044e1eb9db12959e7c82179a8c3'),
 'D':('手动双向三圈_20261212T100859Z','667e1eb950c82520e124b8783a179800fcba2e351827e75e55e2816d848174a9')}
MARKERS='ade626f2b70f7fe8cfbc152d71514b1a1b2e1306e1910463ebe498959d600eb3'
STATUS='1192c4b66d44831293aa86567547c4c4713f72215e29b7948700b56b02aa65f2'
D_SOURCE='3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'


def read(path, *, pin=None, h=None, root=None):
    require(path.resolve()==path and path.is_file(),'input file')
    data=path.read_bytes()
    check=sha256(data).hexdigest()
    if pin is not None:
        require(pin==check,'changed input')
    if h is not None:
        h.update(f'{path.relative_to(root)} {check}\n'.encode())
    return data


def windows():
    c=RAW/SETS['C'][0]
    markers=list(map(json.loads,read(c/'markers.jsonl',pin=MARKERS).splitlines()))
    result=[]
    h=sha256()
    for a,b in zip(markers[::2],markers[1::2],strict=True):
        name=a['name']
        auto=a['collector']=='p30w_auto_actions'
        path=c/'自动补录'/name/'trial.json' if auto else c/'分动作数据'/name/'manifest.json'
        status=json.loads(read(path,h=h,root=c))
        require(a['event']=='start' and b['event']=='end' and name==b['name']==status['name']
                and status['start_ns']==a['host_mono_ns']<b['host_mono_ns']==status['end_ns'],'C windows')
        label=status['execution_status'] if auto else status['status']
        result.append((name,label,status['start_ns'],status['end_ns']))
    require(h.hexdigest()==STATUS and len(result)==21 and
            all(x[3]<=y[2] for x,y in zip(result,result[1:])),'C timeline')
    path=RAW.parent/'P30W_动作整理'/SETS['D'][0]/'主操作段_原频率.npz'
    from io import BytesIO
    with np.load(BytesIO(read(path,pin=D_SOURCE)),allow_pickle=False) as z:
        commands=z['turn_command_board_ns'].tolist()
    require(len(commands)==4 and all(a<b for a,b in commands) and
            all(x[1]<y[0] for x,y in zip(commands,commands[1:])),'D timeline')
    return {'C1':result,'D1':[(f'D{i+7}','command',a,b) for i,(a,b) in enumerate(commands)]}


def cameras(label):
    folder,check=SETS[label]
    root=RAW/folder/'同步影像'
    h=sha256()
    streams={}
    for cam,port in (('video2',4),('video0',3)):
        sub=root/cam
        files=sorted(sub.glob('[0-9]*.jsonl'))
        data=defaultdict(list)
        for part in files:
            for row in map(json.loads,read(part,h=h,root=root).splitlines()):
                t=row['v4l2_mono_ns']
                require(row['v4l2_flags']&0xe000==0x2000 and t>0 and row['jpeg_markers']
                        and row['board_unix_ns']==t+row['clock_offset_ns'],'camera stamp')
                key=(row['epoch'],row['boot_id'])
                data[key].append((row['sequence'],t,row['board_dequeue_mono_ns'],
                                  row['host_rx_mono_ns'],row['board_unix_ns']))
        events=read(sub/'events.jsonl',h=h,root=root)
        formats={(v['epoch'],v['boot_id']):v for v in map(json.loads,events.splitlines()) if v['event']=='format'}
        require(not set(data)-set(formats),'unidentified boot')
        for key,fmt in formats.items():
            epoch,boot=key
            require(fmt['node']==cam and f'/1-1.{port}/' in fmt['sysfs'] and fmt['fps_den']==1 and
                    fmt['fourcc']=='MJPG','USB device')
            arr=np.array(data.get(key,()),dtype=np.int64).reshape(-1,5)
            require(np.all(np.diff(arr,axis=0)>0),'capture chronology')
            streams[cam,epoch]=dict(boot=boot,epoch=epoch,hz=fmt['fps_num'],frames=arr)
    require(h.hexdigest()==check,'metadata drift')
    return streams
