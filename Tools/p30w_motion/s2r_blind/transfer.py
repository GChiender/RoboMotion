"""Offline rejection-only diagnostic on raw P30W D JPEG pairs. No retained images."""
from concurrent.futures import ProcessPoolExecutor
import sys,hashlib,io
from pathlib import Path
from PIL import Image
from s2r_jointloop import camera_run as cam
from s2r_async.schedule import original
from s2r_rgb.inputs import require
from s2r_visibility.edges import quick
from s2r_mission.branch import csv_out
from .observe import classify

def read(v,sha):
    p=cam.f.SOURCE/'同步影像'/v['camera']/('%07d.mjpg'%v['segment'])
    with p.open('rb') as f:
        f.seek(v['offset_bytes'])
        data=f.read(v['length_bytes'])
    require(hashlib.sha256(data).hexdigest()==sha,'source fingerprint')
    with Image.open(io.BytesIO(data)) as image:
        require(image.size==(1280,720) and image.mode=='RGB','format')
        return image.resize((96,54),Image.Resampling.BOX)

def control(im,n,height,right):
    im=im.copy()
    for k in range(n):
        x=95-k if right else k
        a=120+(k%4)*6
        im.paste((a,a+3,a-4),(x,0,x+1,height))
    return classify(im,0)

def score(inputs):
    r,pair=inputs
    i=r['seq']
    rows=[];checks=[]
    for j,(v,record) in enumerate(zip(pair,r['views'],strict=True)):
        require(v['camera']==record['camera'] and v['sequence']==i,'identity')
        im=read(v,record['sha256'])
        before=quick(im,0);after=classify(im,0)
        require(0<=before<=after<=2,'veto only')
        row=dict(session='D',seq=i,cam=v['camera'],sha=record['sha256'],region=r['region'],
            usable=int(not r['invalid'] and r['strict_links'] and not r['alarm'] and not r['people_risk'] and not r['early']),
            alarm=int(record['alarm']),old=int(before==2),veto=int(after==2),added=int(after!=before))
        rows.append(row)
        if i%20==0:
            for n,h in ((6,54),(10,54),(14,54),(24,54),(14,27)):
                side=(i//20+j)%2
                checks.append(dict(seq=i,cam=v['camera'],width=n,height=h,right=side,
                     original=row['veto'],veto=int(control(im,n,h,side)==2)))
    return rows,checks

def run(dest):
    cam.offline()
    pairs,hashes=cam.batches()
    rows=original((Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/本台图像时序01'))
    with ProcessPoolExecutor(4) as pool:
        data=list(pool.map(score,zip(rows,pairs,strict=True),chunksize=24))
    frames,controls=([row for group in items for row in group] for items in zip(*data,strict=True))
    dest.mkdir()
    csv_out(dest/'实录.csv',frames)
    csv_out(dest/'加遮挡.csv',controls)
    print(len(hashes),len(frames),sum(r['added'] for r in frames),len(controls))

if __name__=='__main__':run(Path(sys.argv[1]))
