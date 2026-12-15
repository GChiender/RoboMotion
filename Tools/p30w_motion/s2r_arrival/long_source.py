"""P11 supplemental time series. Read local camera metadata and verify original JPEG ranges."""
from pathlib import Path
import hashlib,json,sys
from itertools import groupby
from s2r_jointloop import camera_run as camera
from s2r_rgb.fresh import CAMS,digest,require
ROOT=(Path.home() / 'Workspace/RoboDog/实验')
SOURCE=ROOT/'P30W_运动采集/步控_20261212T022002_376950376Z'
VISION=ROOT/'P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉'
SIZE=6400
MS=1000000

def longest(keys):
    return max(windows(keys),default=(0,None,None,None),key=lambda x:x[0])

def windows(keys):
    for _,block in groupby(enumerate(keys),key=lambda k:(k[1][0],k[1][1]-k[0])):
        section=[v for i,v in block]
        yield len(section),*section[0],section[-1][1]

def admitted(a,b):
    return (a['boot_id']==b['boot_id'] and (a['epoch'],a['sequence'])==(b['epoch'],b['sequence'])
        and abs(a['board_unix_ns']-b['board_unix_ns'])+a['clock_uncertainty_ns']+b['clock_uncertainty_ns']<=10*MS
        and all(r['v4l2_flags']==73729 and 0<=r['clock_uncertainty_ns']<=MS and r['jpeg_markers']
          and r['board_unix_ns']==r['clock_offset_ns']+r['v4l2_mono_ns'] and r['length_bytes']>0 for r in (a,b)))

def gather():
    root=SOURCE/'同步影像'
    fp=root/'录像来源.json'
    require(json.loads(fp.read_text())['device']=='P30W-C0-HW0D3','device')
    hashes={fp.name:digest(fp)}
    streams=[]
    for cam in CAMS:
        rows={}
        for path in sorted((root/cam).glob('[0-9]*.jsonl')):
            require(not path.is_symlink(),'link')
            hashes[str(path.relative_to(root))]=digest(path)
            end=0
            for i,line in enumerate(path.open()):
                r=json.loads(line)
                k=r['epoch'],r['sequence']
                require(r['offset_bytes']==end,'range')
                end+=r['length_bytes']
                rows[k]=None if k in rows else dict(r,camera=cam,segment=int(path.stem),idx=i,board_ns=r['board_unix_ns'],pts=r['v4l2_mono_ns']/1e9)
            require(path.with_suffix('.mjpg').stat().st_size==end,'size')
        streams.append(rows)
    good=[k for k in sorted(streams[0].keys()&streams[1].keys()) if all(s[k] for s in streams) and admitted(*(s[k] for s in streams))]
    n,ep,start,last=next(window for window in windows(good) if window[0]>=SIZE)
    pairs=[tuple(s[(ep,start+i)] for s in streams) for i in range(SIZE)]
    require(len({r['boot_id'] for p in pairs for r in p})==1,'reboot')
    seen=set()
    for i,pair in enumerate(pairs):
        camera.f.check_pair(*pair)
        for j,r in enumerate(pair):
            if i:
                require(all(0<r[k]-pairs[i-1][j][k]<=250*MS for k in ('board_unix_ns','v4l2_mono_ns','host_rx_mono_ns')),'gap')
            rel=r['camera']+('/%07d.mjpg'%r['segment'])
            path=root/rel
            if rel not in hashes:
                require(not path.is_symlink(),'link')
                hashes[rel]=digest(path)
            with path.open('rb') as fp:
                fp.seek(r['offset_bytes'])
                b=fp.read(r['length_bytes'])
            sha=hashlib.sha256(b).hexdigest()
            require(len(b)==r['length_bytes'] and b.startswith(b'\xff\xd8') and b.endswith(b'\xff\xd9') and sha not in seen,'image')
            seen.add(sha);r['sha256']=sha
    summary=dict(first=start,last=start+SIZE-1,epoch=ep,usable=len(good),longest=longest(good),eligible=[x for x in windows(good) if x[0]>=SIZE],
        count=SIZE,source=str(root),sha256=hashes)
    return pairs,summary

def launch(out):
    from unittest.mock import patch
    camera.offline()
    pairs,info=gather()
    out.mkdir()
    print('admitted',info['first'],info['last'],info['longest'],flush=True)
    camera.lines(out/'pairs.jsonl',pairs)
    net,warm,meta=camera.setup(VISION)
    camera.write(out/'launch.json',dict(offline=True,inputs=info,model=meta,code=digest(Path(__file__)),
        replay=digest(Path(camera.__file__)),pairs=digest(out/'pairs.jsonl'),plan=digest(out.parent/'plan.md')))
    with patch.object(camera.f,'SOURCE',SOURCE):
        camera.replay(net,warm,pairs,out/'gpu.jsonl')

if __name__=='__main__':launch(Path(sys.argv[1]))
