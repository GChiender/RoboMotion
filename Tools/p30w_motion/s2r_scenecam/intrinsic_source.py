"""Read-only hardware inventory, clock histories and archived forward/lateral checks."""
from pathlib import Path
from xml.etree import ElementTree
import importlib.util
import json
import re

import cv2
import numpy as np
import yaml

from s2r_refuge import optic_source as prior
from s2r_reserve.cam_source import require,sha,SESSIONS
from .intrinsic_math import skew

BASE=SESSIONS['D'].parents[1]
HW=BASE/'P30W_can3_相机_20261210T055907Z'
BOARD=HW/'主板文件'
U=BOARD/'share/latentos_assets/robot/P30W/C0/HW0D3'
INFO=BOARD/'share/latentos_config/robot/P30W/C0/HW0D3/robot/camera_info.yaml'
ACTION=BASE/'P30W双RGB_20261211/motion'
CAMS=('video0','video2')
PINS={
    HW/'board-sha256.txt':'0e16d69f14816173645c521c8176f74b50197fc42639d662d084c002c81e2fa6',
    HW/'camera-board.txt':'999f0701757524b246da00b3181815f7e48ccd76f1ad9965b207a173de839d1a',
    HW/'camera-formats.txt':'5459cead15c2d40151836ca2cdc5f80c100e56befbfa411be20411a458187f3b',
    ACTION/'dual_motion.py':'d1174fcf4579c1f55131ecbe72386a0d0a942252656e113d0f42f68c888ce578',
    ACTION/'results/summary.json':'0cc35e271d126e12b9816992a0651ad95ca2343cee58556364ea0d864856d570',
    prior.HISTORY:prior.PINS[prior.HISTORY],
    SESSIONS['C']/'同步影像/video0/events.jsonl':'6e325025284d4bafcd4b93466cd16b3441a4698cd62a2c32597e8f0671c8b61b',
    SESSIONS['C']/'同步影像/video2/events.jsonl':'f94e8f1937544377acf3af2998453221340d97cbb631a8b599681e3ab5ac5879',
    SESSIONS['D']/'同步影像/video0/events.jsonl':'d085afabea17d13633b4f12db226af4d77d53cedb717b22884c6d11b88b1202c',
    SESSIONS['D']/'同步影像/video2/events.jsonl':'c9589489d5bf0f449569ebcfbc12c5be0c25a971711cbc53c38d0e9798a56b09'}


def header():
    for p,h in PINS.items():require(sha(p)==h,'changed '+p.name)
    files=[INFO,U/'p30w_c0_hw0d3.urdf',U/'data/output/output.urdf',
           U/'data/meshes/meshes_simplify/TRUNK.STL']
    inventory=(HW/'board-sha256.txt').read_text().splitlines()
    for p in files:require(sha(p)+'  '+p.relative_to(BOARD).as_posix() in inventory,'device manifest')
    roots=[ElementTree.parse(p).getroot() for p in files[1:3]]
    for root in roots:
        require(len(root.findall('link'))==17 and len(root.findall('joint'))==16 and
                not re.search('camera|optical|sensor',ElementTree.tostring(root,encoding='unicode'),re.I),
                'unexpected sensor')
    base=roots[0].find("link[@name='base_link']")
    require(base.find('visual/geometry/mesh').get('filename').endswith('TRUNK.STL'),'mesh')
    boxes=base.findall('collision')[1:]
    require(len(boxes)==2,'head and tail')
    raw=files[-1].read_bytes()
    n=int.from_bytes(raw[80:84],'little')
    require(len(raw)==84+n*50,'STL')
    xyz=np.ndarray((n,3,3),dtype='<f4',buffer=raw,offset=96,strides=(50,12,4)).reshape((-1,3))
    info=yaml.safe_load(INFO.read_text())['cameras']
    require(len(info)==2,'camera inventory')
    result=[]
    for sign,cam,part,nominal in zip([1,-1],['video2','video0'],boxes,info):
        center=np.fromstring(part.find('origin').get('xyz'),sep=' ')
        size=np.fromstring(part.find('geometry/box').get('size'),sep=' ')
        c=nominal['capture']
        path=nominal['identity']['usb']['paths'][0]
        port=re.search(r'0:(1\.\d):1\.0-video-index0',path)[1]
        require(sign*center[0]>0 and c['format']=='mjpeg','hardware')
        result.append(dict(inferred_cam=cam,name=nominal['id'],configured_usb=port,
                    width=c['width'],height=c['height'],fps=c['fps'],
                    box_x=center[0],box_z=center[2],box_dx=size[0],box_dz=size[2],
                    mesh_limit_x=sign*float(np.max(sign*xyz[:,0])),old_x=.30*sign,
                    urdf_sha=sha(files[1]),config_sha=sha(INFO),mesh_sha=sha(files[-1])))
    return result


def clock():
    rows=[]
    board=(HW/'camera-board.txt').read_text()
    with np.load(prior.HISTORY,allow_pickle=False) as z:
        for name,ep in [('D',1),('C',1),('C',2)]:
            label=name+str(ep)
            a,b=[z[label+s] for s in ['rear','front']]
            ids,gap=skew(a[:2],b[:2])
            _,board_gap=skew(a[[0,3]],b[[0,3]])
            gap=gap*1e-6
            r=dict(session=name,epoch=ep,pairs=len(ids),min_ms=gap.min(),
                p05_ms=np.percentile(gap,5),median_ms=np.median(gap),p95_ms=np.percentile(gap,95),
                max_ms=gap.max(),rear_later=int((gap>0).sum()),abs_over10=int((abs(gap)>10).sum()),
                median_abs_vs_old_ms=np.median(abs(gap+4)),board_median_ms=np.median(board_gap)*1e-6)
            boots=[]
            for x,cam in zip((a,b),CAMS):
                f=SESSIONS[name]/'同步影像'/cam/'events.jsonl'
                records=[json.loads(s) for s in f.read_text().splitlines()]
                meta,=[s for s in records if s['event']=='format' and s['epoch']==ep]
                boots.append(meta['boot_id'])
                port=re.search(r'1-(1\.\d):1\.0$',meta['sysfs'])[1]
                speed=meta['fps_num']/meta['fps_den']
                require((meta['node'],meta['fourcc'],meta['width'],meta['height'],speed)==
                        (cam,'MJPG',1280,720,10) and ':'.join([port,'1.0-video-index0 -> ../../'+cam]) in board,
                        'UVC metadata')
                seq,t,recv=x[:3]
                data=dict(usb=port,format=meta['fourcc'],width=meta['width'],height=meta['height'],
                      setup_hz=speed,rows=len(t),unpaired=len(t)-len(ids),
                      actual_hz=1e9*(len(t)-1)/(t[-1]-t[0]),median_period_ms=np.median(np.diff(t))*1e-6,
                      dequeue_ms=np.median(recv-t)*1e-6,max_gap_ms=np.max(np.diff(t))*1e-6,
                      missing=int(seq[-1]-seq[0]+1-len(t)),meta_sha=sha(f))
                r.update({cam+'_'+k:v for k,v in data.items()})
            require(boots[0]==boots[1],'different epoch')
            rows.append(r)
    return rows


class Steps:
    def __init__(self):self.rows=[]
    def writerow(self,r):self.rows.append(r)


def movement():
    script=ACTION/'dual_motion.py'
    require(sha(script)==PINS[script],'source')
    spec=importlib.util.spec_from_file_location('motion',script)
    motion=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(motion)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    result=[]
    for old in json.loads((ACTION/'results/summary.json').read_text())['clips']:
        name=old['name']
        if not re.fullmatch('(前进|左横移|右横移)_00[1-5]',name):continue
        folder=SESSIONS['C']/'分动作数据'/name
        require(all(sha(folder/k)==v for k,v in old['index_sha256'].items()),'action index')
        source=motion.load_rows(folder)
        if name=='左横移_001':
            start=max(r['board_unix_ns'] for r in source)-15_000_000_000
            source=[r for r in source if r['board_unix_ns']>=start]
        steps=Steps()
        r=motion.replay(folder,source,name,steps)
        require(r['paired_jpeg_sha256']==old['paired_jpeg_sha256'] and r['paired']==old['paired'],'clip')
        result.append({k:r[k] for k in ['name','paired','valid_steps','duration_s','front_dx_px','rear_dx_px',
                  'front_expansion','rear_expansion','yaw_valid_deg','estimate','paired_jpeg_sha256']}|
                dict(prior=old['estimate'],opencv=cv2.__version__,clip_status=old['export_status']))
    require(len(result)==9,'motion support')
    return result
