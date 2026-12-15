"""CPU audit of already stored frames. No simulated or actual movement is requested."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json,ctypes as ct,subprocess,sys
import numpy as np
from s2r_lighting.scene import LENS,Room
from s2r_unified.guard import Evidence
from .repeat import MS,capture,raw_change

BASE=Path(__file__).resolve().parents[1]
HERE=BASE.parents[1]/'unit_tests/task_p30w_s2r_interleave/repeat'
LAB=(Path.home() / 'Workspace/RoboDog/实验')
SESSION='手动双向三圈_20261212T100859Z'
ROOT=LAB/'P30W_仿真训练'/SESSION
TRIAL=ROOT/'视觉/巡检时序01'
PIN='4968638501301f3be22a4f97f21980166b61e63889db2d2e243920f2c1facdd9'
PINS={'s2r_lighting/scene.py':'6edb457fb8c5f605b0580786dcc868dd9400e2444dbf1565348d1fcc6ddf5f79',
 's2r_lighting/rays.cc':'f8edcc8bcf7c33d3abef38c1435edc11b0a476e2a5abce8991e2f3d43f6b89ea',
 's2r_frameguard/observer.py':'a7a2ea046f5fff65c6903326809373931a7dafe2dd33d21845481b237910aa60',
 's2r_unified/real.py':'2604000a1fd85748e0a7b092b12215d5187e6249c7a3eaefbe7bc86006f42af6',
 's2r_unified/real_long.py':'d4c5efb416a0191a602fe90f8c2ecc17c586e44029f72605e8abf3e790f46707',
 's2r_unified/guard.py':'14c5310ff747ead29052ee6db67a69d28a2dd5a7af783d713854c4d3e9a1d2bf'}

def check(value,text):
    if not value:raise ValueError(str(text))

def digest(f):
    with f.open('rb') as stream:return __import__('hashlib').file_digest(stream,'sha256').hexdigest()

def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def rows(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))

@lru_cache(None)
def renderer(scale):
    # Retain the archived equations through colour * gain. Change the sampling grid only.
    source=BASE/'s2r_lighting/rays.cc'
    check(scale in (1,2,4) and digest(source)==PINS['s2r_lighting/rays.cc'],'ray version')
    text=source.read_text()
    edits={'unsigned char *out':'double *out','v<54;':f'v<{54*scale};','u<96;':f'u<{96*scale};',
           'u-47.5':f'u-{48*scale-.5}','v-26.5':f'v-{27*scale-.5}'}
    for j,k in enumerate('rgb'):
        edits[f'out[{j}]=clamp(int((color.{k}+light)*gain+.5),0,255);']=f'out[{j}]=(color.{k}+light)*gain;'
    for old,new in edits.items():
        check(text.count(old)==1,old)
        text=text.replace(old,new)
    with TemporaryDirectory(prefix='repeat-analysis-') as d:
        binary=Path(d)/'diagnostic.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-x','c++','-','-o',str(binary)],
                       input=text.encode(),check=True)
        func=ct.CDLL(str(binary)).camera
        func.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]+[ct.c_double]*4
        func.restype=None
        return func

def scene_view(room,pose,side,point,scale):
    pose=np.ascontiguousarray(pose,dtype=np.float64)
    check(pose.shape==(7,) and np.isfinite(pose).all() and side in (0,1),'pose')
    image=np.empty((54*scale,96*scale,3),np.float64)
    f,k,offset=LENS[side]
    renderer(scale)(pose.ctypes.data,side,room.world.ctypes.data,room.n,
        point.ctypes.data if point is not None else None,image.ctypes.data,f*scale,k,offset,room.power)
    return image

def marker(cfg,stamp):
    # The three archived windows with foreground fall on the first crossing.
    t=stamp/MS-cfg['reference']
    if not cfg['target'] or t >=1440 or t< -3648:return None
    if t < -1648:l=-3.+.000625*(t+3648)
    elif t<=0:l=-1.75+1.03*(t+1648)/1648
    else:l=-.72+t*.001
    x,y,h=cfg['anchor']
    lateral=cfg['side']*l
    return np.array([x+cfg['distance']*np.cos(h)-lateral*np.sin(h),
                     y+cfg['distance']*np.sin(h)+lateral*np.cos(h)])

def quantize(v):
    return np.clip(v+.5,0,255).astype(np.uint8)

def six(cfg,geometry,samples,images,side):
    room=Room(geometry)
    check(len(samples)==6 and np.all(np.diff(samples[:,3])>0),'six timestamps')
    Q=samples[:,6:]
    points=[marker(cfg,int(r[3])) for r in samples]
    raw=np.stack([room.frame(q,side,p) for q,p in zip(Q,points)])
    check(np.array_equal(raw,images) and raw_change(raw)==0,'re-render at original resolution')
    out={}
    for scale in [1,2,4]:
        before=np.stack([scene_view(room,q,side,p,scale) for q,p in zip(Q,points)])
        value=quantize(before)
        out[f'pre_{scale}x']=raw_change(before)
        out[f'quant_{scale}x']=raw_change(value)
        out[f'pixel_sites_{scale}x']=int(np.any(value[1:]!=value[:-1],axis=(0,3)).sum())
        if scale==1:
            check(np.array_equal(raw,value),'exact rounding')
            out.update(max_range=float(np.ptp(before,axis=0).max()),avg_range=float(np.ptp(before,axis=0).mean()))
        else:
            averaged=before.reshape(6,54,scale,96,scale,3).mean(axis=(2,4))
            out[f'mean_{scale}x']=raw_change(quantize(averaged))
    return out

def episode(base,site,arm,row,checkfile):
    root=TRIAL/base/'试验/pauseC/4/ok'/site/'单穿'
    rgb,=root.rglob(site+'-rgb.npz')
    with np.load(checkfile(rgb),allow_pickle=False) as z:pixels=z['rgb'];clock=z['clock']
    with np.load(checkfile(root/'unified.npz'),allow_pickle=False) as z:g=z['received']
    with np.load(checkfile(root/'camera.npz'),allow_pickle=False) as z:ex=z['exposure'];pairs=z['pairs']
    n=len(g)
    check(n==int(row['checked']) and np.array_equal(g[:,1],pairs[:n,0]-1)
       and np.array_equal(clock[:2*n:2,0],g[:,2]) and np.all(np.diff(g[:,:3],axis=0)>0)
       and np.all(np.diff(pairs[:,1:3],axis=0)>0) and np.all(np.diff(g[:,1])==1)
       and np.all(g[:,10]==(g[:,0]>3000)) and np.array_equal(ex[:,3],pairs[:,1:3].ravel()),'sample identity')
    history=[]
    observer=Evidence()
    match=0;cut=None
    data=np.empty((n,7))
    # Hash both archived images independently for each actual delivery.
    for j,r in enumerate(g):
        h=tuple(sha256(pixels[2*j+k]).digest() for k in (0,1))
        data[j]=(*capture(observer,history,int(r[1]),int(r[2]),*r[3:6],h,bool(r[10]))[:4],
                 bool(r[10]),observer.alarm,int(observer.reject()))
        if not observer.alarm:
            match+=int(bool(observer.raw))
        elif cut is None:cut=j
    check(np.array_equal(data,g[:,6:]),'observer disagreement')
    check((cut is None)==(row['reason']=='complete'),'review')
    site_summary=dict(arm=arm,site=site,pairs=n,early_triples=match,
                      first_alarm_ms=None if cut is None else int(g[cut,0]),outcome=row['reason'])
    if cut is None:return site_summary,None,[]
    j=cut
    mask=int(g[j,11]);side=mask-1
    check(j>=6 and mask in (1,2) and int(row['fault_ms'])==int(g[j,0]) and not g[j,7] and g[j,8+side]==1,
          'not a stationary six-frame event')
    ids=2*np.arange(j-5,j+1)+side
    images=pixels[ids]
    check(raw_change(images)==0 and np.array_equal(ex[ids,2],np.full(6,side)) and
          not np.array_equal(images[0],pixels[ids[0]-2]),'same side and onset')
    check(len(np.unique(ex[ids,6:],axis=0))==6,'simulated pose repeats')
    design=json.loads(checkfile(root/'设计.json').read_text())
    batch,_,name=design['jobs'][0][:3]
    cfg=design['cases'][batch]['cfg']
    Q=ex[ids,6:]
    turn=np.degrees(2*np.arccos(np.clip(abs(Q[0,3:]@Q[-1,3:]),0.,1.)))
    # Without a changing scene or pose, rerendering and copying are indistinguishable.
    stationary=Room(cfg['maps'][site])
    pt=marker(cfg['conditions'][name][site],int(ex[ids[0],3]))
    copies=[stationary.frame(Q[0],side,pt) for _ in range(6)]
    check(raw_change(copies)==0 and np.array_equal(copies[0],images[0]),'fixed pose')
    rec=dict(arm=arm,site=site,camera=('front','rear')[side],first_serial=int(g[j-5,1]),serial=int(g[j,1]),
             alert_ms=int(g[j,0]),span_ms=(ex[ids[-1],3]-ex[ids[0],3])/MS,
             original_front_three_ms=(pairs[j,1]-pairs[j-2,1])/MS,
             three_ms=(ex[ids[-1],3]-ex[ids[-3],3])/MS,
             triple_observed_ms=int(g[j-3,0]),trigger_age_ms=g[j,0]-ex[ids[-1],3]/MS,
             fixed_pose_changes=raw_change(copies),moving=int(g[j,7]),trajectory_mm=1000*np.linalg.norm(Q[-1,:3]-Q[0,:3]),tilt_and_yaw_deg=turn,
             prior_changed_pixels=int(np.any(images[0]!=pixels[ids[0]-2],axis=2).sum()),
             **six(cfg['conditions'][name][site],cfg['maps'][site],ex[ids],images,side))
    detail=[]
    for k,l in enumerate(ids):
        ix=l//2
        detail.append(dict(arm=arm,site=site,side=side,serial=int(g[ix,1]),stamp_ns=int(ex[l,3]),
              receipt_ms=int(g[ix,0]),rgb_sha256=sha256(pixels[l]).hexdigest(),
              raw=int(g[ix,6]),moving=int(g[ix,7]),period=int(g[ix,8+side]),alarm=int(g[ix,11])))
    return site_summary,rec,detail

def run():
    pin=TRIAL/'SHA256SUMS'
    check(digest(pin)==PIN,'prior version')
    for p,h in PINS.items():check(digest(BASE/p)==h,p)
    manifest={k:h for h,k in (line.split('  ',1) for line in pin.read_text().splitlines())}
    def checked(p):
        check(p.resolve()==p and digest(p)==manifest[str(p.relative_to(TRIAL))],p)
        return p
    reports=[];sixrows=[];frames=[]
    for base,group,arm in [('正式','三十','rate30'),('半速','十五','rate15'),('代入','候选','v10')]:
        trial=rows(checked(TRIAL/group/'执行.csv'))
        check(len(trial)==32,'sites')
        for row in trial:
            a,b,f=episode(base,row['site'],arm,row,checked)
            reports.append(a)
            if b:sixrows.append(b)
            frames.extend(f)
        print(arm,len(reports),len(sixrows),flush=True)
    check(len(sixrows)==28 and len(frames)==168 and sum(r['pairs'] for r in reports)==524630,'totals')
    return {'全部仿真':reports,'量化':sixrows,'触发链':frames}
