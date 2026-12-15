"""Read only pinned simulation archives. No timing resampling, no source images written."""
from pathlib import Path
from hashlib import sha256
import os,json
import numpy as np
from s2r_interleave.repeat_sim import BASE,rows,check,digest,PINS
from s2r_split.rear_guard import summarize
from s2r_split.rear_faults import keys

TESTS=BASE.parents[1]/'unit_tests'
HERE=TESTS/'task_p30w_s2r_headstart/patch'
PREV=TESTS/'task_p30w_s2r_split/main'
ONE=TESTS/'task_p30w_s2r_isolation/main'
TABLE=PREV/'评估area/执行.csv'
PILOT=ONE/'评估isolated/执行.csv'
D=Path(__file__).parent
PINS_LOCAL={
 TABLE:'a382ec8dacff98955759da2e6875def2e336ac482b43f4a8e3798741b35caf1c',
 PILOT:'4b010cd858a36ab79c9daaa05648364ca2cb2eb79892a82b48f8957f59cca37f',
 HERE/'plan.md':'da3cf169f7438195f4607e2f27c1fa71a3f125a371398bad04e6807f04248d94',
 D/'patch.py':'33aa07a7a00f8d0ed18a8c23ed7a7d216e89484ff8a192f995a1004c7dba5247',
 D/'patch_case.py':'5b3154b697bfd978d8523af8bee547cdbd4fec2b2ff04ea06a3dbf0c494221b2',
 D/'patch_jpeg.py':'4a19d843ae577bbf04357a9dd04ae48ecc0ae97ca49cda0a91e817b3226e5c3c',
 BASE/'s2r_split/rear_guard.py':'1fc8d46cc310db07716f25bcb006a62ef362a4add30c48c402ed1fbe89742792',
 BASE/'s2r_split/rear_faults.py':'ad4b017da922602d319fe4185c80e20d5bbe6b1c4d91dce62525267d06ac6b39',
 BASE/'s2r_interleave/repeat.py':'3456988e69c0aa1321848774b06f8c510e104b8e904fd5ebd3e33839c2fca0e2',
 BASE/'s2r_interleave/repeat_sim.py':'349e1c64bc5b207d4961964a21072fe77acd819d0d5a9aae530d2031d12db38e',
 **{BASE/k:v for k,v in PINS.items() if 'lighting' not in k}}

def check_source(f,expected):
    check(f.resolve()==f and digest(f)==expected,f)
    return dict(path=str(f.relative_to(BASE.parents[1])),sha256=expected)

def checks():
    check(os.sched_getaffinity(0)<={24,25},'affinity')
    return [check_source(f,val) for f,val in PINS_LOCAL.items()]

def map_rows():
    catalog=rows(TABLE)
    check([x['site'] for x in catalog]==[f'V{j}' for j in range(701,733)],'map set')
    check(len(set(x['shape_sha256'] for x in catalog))==32,'unique layouts')
    origin,=[x for x in rows(PILOT) if x['site']=='V724']
    yield 'old',origin
    for x in catalog:
        site=x['site']
        yield ('pilot' if site=='V724' else 'holdout' if site>'V724' else 'extension'),x

def load(group,meta):
    site=meta['site']
    base=(ONE/'实跑isolated' if group=='old' else PREV/'实跑area')/'试验/pauseC/4/ok'/site/'单穿'
    source,=base.rglob(site+'-rgb.npz')
    trace=base/'unified.npz'
    time=base/'camera.npz'
    pins=[check_source(x,meta[k]) for x,k in [(source,'rgb_sha'),(trace,'monitor'),(time,'clock_sha')]]
    with np.load(source,allow_pickle=False) as z:rgb=z['rgb'];clock=z['clock']
    with np.load(time,allow_pickle=False) as z:pairs=z['pairs'];ex=z['exposure']
    with np.load(trace,allow_pickle=False) as z:r=z['received']
    n=len(r)
    check(len(pairs)==int(meta['pairs']) and rgb.shape==(2*len(pairs),54,96,3) and
          n==int(meta['delivered']) and n>=8 and np.array_equal(ex[:,[1,2,4,5]],clock)
          and np.array_equal(ex[:,3],pairs[:,1:3].flatten()) and np.all(np.diff(pairs[:,1:3],axis=0)>0)
          and np.array_equal(r[:,1],pairs[:n,0]-1) and np.all(np.diff(r[:,1])==1)
          and np.all(np.diff(r[:,[0,2]],axis=0)>0) and np.array_equal(r[:,2],clock[:2*n:2,0])
          and np.array_equal(r[:,10],r[:,0]>3000),'trace')
    images=rgb[:2*n].reshape(n,2,54,96,3)
    hashes=keys(images)
    check(np.array_equal(summarize(r,hashes),r[:,6:]),'unchanged protection replay')
    if group!='old':check(not np.any(r[:,11]),'area baseline already latched')
    return r,images[:,1],hashes,pairs,pins
