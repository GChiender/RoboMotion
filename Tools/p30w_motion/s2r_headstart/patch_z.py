"""Unseen Z map test of the post-V candidate, using archived 100 ms exposures."""
from pathlib import Path
from hashlib import sha256
import json,sys,os
import numpy as np
from .patch_source import HERE,TESTS,TABLE,checks,rows,digest,check
from .patch import classes
from .patch_case import balanced,entries,KINDS,NEGATIVE,ORDER,diagnose
from .patch_confirm import strict
from .patch_run import lock
from s2r_interleave.repeat_sim import ROOT,write

Z=ROOT/'视觉/陌生地图01'
GRID=Z/'试验/空场/guard_empty_clear_forecast/medium/avoid_clear/lookout/mask/alert'
ADDITIONS={Z/'SHA256SUMS':'446515db4dc35a47f922cb28b3b7b4aa5b650e18c5a0a78e0f90cf797102e4f8',
     Path(__file__).with_name('patch_confirm.py'):'041d1420ea0a4237ad0e581f5cc321ed729f17210aa6969ea086fe7d2978d73f',
     HERE/'确认计划.md':'ef99b737914a7f6843fa47c3da868321f0ebc9164134991d8e1e71e0441761c5',
     HERE/'实拍计划.md':'469a1f60cbb7b3ce223cc4b1134fc1fc2be03e48c212de2db0db74ccdcd7fd33'}

def confirm():
    check(json.loads((HERE/'冻结.json').read_text())['locked']==lock(),'frozen V')
    for p,h in ADDITIONS.items():check(digest(p)==h,p)
    catalog={x.split('  ',1)[1]:x[:64] for x in (Z/'SHA256SUMS').read_text().splitlines()}
    fixed=Z/'地图冻结.json'
    check(digest(fixed)==catalog['地图冻结.json'],'Z maps')
    z=json.loads(fixed.read_text())['table']
    hashes=set(x['shape_sha256'] for x in z)
    check(len(hashes)==len(z)==32 and hashes.isdisjoint({x['shape_sha256'] for x in rows(TABLE)}),'new layouts')
    return z,catalog

def data(site,catalog):
    f=GRID/(site+'-rgb.npz')
    trace,=GRID.glob('**/'+site+'_sr9_flat_clean/trace.npz')
    hashes=[]
    for x in (f,trace):
        rel=str(x.relative_to(Z))
        check(x.resolve()==x and digest(x)==catalog[rel],rel)
        hashes.append(dict(file=rel,sha256=catalog[rel]))
    with np.load(f,allow_pickle=False) as z:
        clock=z['clock'];im=z['rgb'][1::2]
    with np.load(trace,allow_pickle=False) as z:
        obs=z['observations'];check(list(z['columns'][2:5])==['x','y','heading'],'motion')
    t=clock[1::2,0]
    check(np.all(np.diff(t)==100) and np.all(clock[1::2,1]==1) and t[0]==0,'Z clock')
    n=int(np.searchsorted(t,obs[-1,0],side='right'))
    t=t[:n]
    idx=(t/20).astype(int)
    check(np.array_equal(obs[idx,0],t),'observation times')
    r=np.zeros((n,13))
    r[:,0]=r[:,2]=t;r[:,1]=np.arange(n)
    r[:,3:5]=obs[idx,2:4]
    r[:,5]=np.unwrap(obs[idx,4])
    diff=r[2:,3:6]-r[:-2,3:6]
    r[2:,7]=(np.linalg.norm(diff[:,:2],axis=1)>.002)|(np.abs(diff[:,2])>.01)
    return im[:n],r,hashes

def run(folder):
    maps,catalog=confirm()
    allrows=[];negative=[];coverage=[];pins=[]
    for entry in [None]+maps:
        if entry is None:
            # The optional prior loader has CPU affinity checks for its own project.
            # Use the same pinned rear source already verified in this experiment.
            from .patch_source import load,map_rows
            split,old=next(map_rows())
            r,x,_,_,_=load(split,old)
            chosen=idxs=[int(np.where(r[:,1]==k)[0][0]) for k in (125,244)]
            site='V724';layout=old['shape_sha256']
        else:
            site=entry['site'];layout=entry['shape_sha256']
            x,r,h=data(site,catalog);pins.extend(h)
            start=int(np.searchsorted(r[:,0],3000,side='right'))
            idxs=range(start,len(r)-7,8)
            chosen=balanced({j:classes(r[j:j+8]) for j in idxs})
        print('windows',site,len(idxs),len(chosen),flush=True)
        coverage.append(dict(site=site,layout=layout,frames=len(x),eligible=len(idxs),selected=len(chosen)))
        for j in idxs:
            ims=x[j:j+8];block=r[j:j+8]
            q=np.random.default_rng([6302,int(site[1:]),j]).choice(np.arange(32,97),8,replace=False)
            q0=block[0,0]
            meta=dict(site=site,serial=int(block[0,1]),section=classes(block),start_ms=q0,
                 span6_ms=block[5,0]-q0,sha256=sha256(np.ascontiguousarray(ims)).hexdigest())
            for kind in (KINDS if j in chosen else ('clean',)):
                images,blobs=entries(ims,kind,q)
                stats=strict(images,block,blobs)
                initial=diagnose(images,block,blobs)
                row=dict(**meta,kind=kind,positive=int(kind not in NEGATIVE),
                    quality='-'.join(map(str,ORDER if kind.startswith('ordered') else q)) if blobs else '',
                    first_rgb=int(initial['rgb'] is not None),first_packet=int(initial['packet'] is not None),**stats)
                if kind=='clean':negative.append(row)
                if j in chosen:allrows.append(row)
    for name,items in [('追加自然',negative),('追加对照',allrows),('追加覆盖',coverage),('追加输入',pins)]:
        write(folder/(name+'.csv'),items)

if __name__=='__main__':run(Path(sys.argv[1]))
