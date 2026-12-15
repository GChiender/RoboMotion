"""Reconstruct near-identical camera viewpoints. Only existing visual matches select turns."""
from .parallax_math import residual,angular,blend
from s2r_async.clock_tools import read,signed,write,digest,need,dump
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import sqlite3,json,cv2,numpy as np

CAMS=('video0','video2')
SIZES=(.25,.5,1.,2.,4.,8.)

def track(a,b,x,offset):
    params=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.005),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    y0=x.copy();y0[:,0]+=offset
    y,ok,error=cv2.calcOpticalFlowPyrLK(a,b,x,y0,**params)
    r,good,back=cv2.calcOpticalFlowPyrLK(b,a,y,x.copy(),**params)
    discrepancy=np.linalg.norm(x-r,axis=1)
    valid=(ok[:,0]>0)&(good[:,0]>0)&(error[:,0]<=18)&(back[:,0]<=18)&(discrepancy<=.75)
    valid&=(y[:,0]>=12)&(y[:,0]<628)&(y[:,1]>=12)&(y[:,1]<340)
    return y,valid,discrepancy

def perturb(z,x,y,mask):
    """Analytic coordinate changes, no writing or modifying camera images."""
    if mask=='plane':return y+[z,0]
    if mask=='moving':return y+np.c_[z*((x[:,0]>160)&(x[:,0]<304)&(x[:,1]<182)),np.zeros(len(x))]
    if mask=='layers':return y+np.c_[z*((x[:,0]//72)%2),np.zeros(len(x))]
    if mask=='radial':
        rays=x-[320,180]
        return y+z*((x[:,0]//72)%2)[:,None]*rays/200
    raise ValueError(mask)

class Trial:
    def __init__(self,s,out,g):
        self.s=s;self.out=out;self.g=g
        root=out.parent/'转向回环01'
        led=out.parent/'图像交付核对01'
        index=read(signed(led,'原片.csv'))
        self.meta={(r['camera'],int(r['seq'])):r for r in index}
        self.blocks={c:{int(r['sequence']):float(r['dx']) for r in read(signed(root,c+'.csv'))} for c in CAMS}
        self.scale={r['camera']:float(r['px_per_turn']) for r in read(signed(root,'纯视觉长转.csv')) if r['event']=='1'}
        self.matches={(int(r['event']),r['camera'],int(r['i']),int(r['j'])):r
            for r in read(signed(root,'回环候选.csv')) if r['agree']=='1'}
        self.ret=[r for r in read(signed(root,'双路回环.csv')) if (int(r['event'])<=2)==(g=='D1')]
        dbfile=s/'时间对齐/逐帧IMU.sqlite3'
        need(digest(dbfile)==json.loads(signed(led,'版本.json').read_text())['sources']['同步影像/时间对齐/逐帧IMU.sqlite3'],'IMU source')
        db=sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        ts,hs,wx,wy,wz=map(np.asarray,zip(*db.execute('SELECT send_ns,host_rx_mono_ns,wx,wy,wz FROM imu ORDER BY id')))
        self.ts=ts;self.hs=hs;self.wz=wz;self.omega=np.linalg.norm(np.stack((wx,wy,wz)),axis=0)
        self.frames={}

    @lru_cache(96)
    def frame(self,c,i):
        r=self.meta[c,i];m=self.s/c/('%07d.mjpg'%int(r['segment']))
        with m.open('rb') as f:
            f.seek(int(r['offset']));b=f.read(int(r['length']))
        need(sha256(b).hexdigest()==r['sha256'],'source frame')
        im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
        need(im.shape==(360,640),'shape')
        return im

    def when(self,c,i):return int(self.meta[c,i]['board_ns'])

    def gyro(self,a,b):
        l,r=np.searchsorted(self.ts,[a,b])
        need(0<l<r<len(self.ts),'support')
        sl=slice(l-1,r+1)
        rel=np.r_[a,self.ts[l:r],b]-a
        wz=np.interp(rel,self.ts[sl]-a,self.wz[sl])
        return dict(start_ns=a,stop_ns=b,peak_rad_s=float(self.omega[sl].max()),
             yaw_deg=float(np.rad2deg(np.trapz(wz,rel*1.e-9))),board_gap_ns=int(np.diff(self.ts[sl]).max()),
             host_gap_ns=int(np.diff(self.hs[sl]).max()),first_id=int(l),last_id=int(r+1))

    def evaluate(self,job):
        c,i,j,e,turns=job
        a=self.frame(c,i)
        mask=np.zeros_like(a);mask[24:296,32:608]=255
        x=cv2.goodFeaturesToTrack(a,700,.005,6.,mask=mask,blockSize=5).reshape(-1,2)
        rows=[];pulses=[]
        def add(name,p,q,frac,t,xy,valid,back):
            meta=dict(camera=c,event=e,turns=turns,seq=i,variant=name,j=p,k=q,fraction=frac,n0=len(x),
                 fb_median=float(np.median(back[valid])) if valid.any() else None,**self.gyro(self.when(c,i),t))
            score=residual(x[valid],xy[valid])
            score.update(angular_proxy=None if score['h50'] is None else angular(score['h50'],self.scale[c]))
            rows.append(dict(**meta,**score))
        if not e:
            y,m,fb=track(a,self.frame(c,j),x,0.)
            add('quiet',j,j,0.,self.when(c,j),y,m,fb)
            for method in ('plane','layers','moving','radial'):
                for d in SIZES:
                    changed=perturb(d,x[m],y[m],method)
                    z=residual(x[m],changed)
                    pulses.append(dict(camera=c,seq=i,mask=method,px=d,**z))
            return rows,pulses
        r=self.matches[e,c,i,j]
        frac=(float(r['q_patch'])+float(r['q_sift']))/2
        a0=self.when(c,j);a1=self.when(c,j+1)
        target=a0+round(frac*(a1-a0))
        need(target==int(r['return_ns']),'frozen visual return stamp')
        y0,m0,b0=track(a,self.frame(c,j),x,2.*float(r['patch0']))
        y1,m1,b1=track(a,self.frame(c,j+1),x,2.*float(r['patch1']))
        add('loop',j,j+1,frac,target,blend(y0,y1,frac),m0&m1,np.maximum(b0,b1))
        if frac<.5:add('nearest',j,j,0.,a0,y0,m0,b0)
        else:add('nearest',j+1,j+1,0.,a1,y1,m1,b1)
        # Local two-sided temporal interpolation. Its deviation from the query estimates motion artifacts.
        lo=self.when(c,i-1);hi=self.when(c,i+1)
        f=(self.when(c,i)-lo)/(hi-lo)
        y0,m0,b0=track(a,self.frame(c,i-1),x,-2*self.blocks[c][i])
        y1,m1,b1=track(a,self.frame(c,i+1),x,2*self.blocks[c][i+1])
        add('local',i-1,i+1,f,hi,blend(y0,y1,f),m0&m1,np.maximum(b0,b1))
        add('one_step',i+1,i+1,0.,hi,y1,m1,b1)
        return rows,pulses

    def run(self):
        start=0 if self.g=='D1' else 32
        jobs=[(c,400+57*k,450+57*k,0,0) for k in range(start,start+32) for c in CAMS]
        for a in self.ret:
            for c in CAMS:jobs.append((c,int(a['i']),int(a['j'+c[-1]]),int(a['event']),int(a['turns'])))
        cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
        with ThreadPoolExecutor(3) as pool:allrows=list(pool.map(self.evaluate,jobs))
        rows=sum((t[0] for t in allrows),[])
        pulse=sum((t[1] for t in allrows),[])
        keys=sorted({(r['camera'],r[k])for r in rows for k in ('seq','j','k')})
        write(self.out/(self.g+'帧.csv'),[self.meta[k] for k in keys])
        write(self.out/(self.g+'窗口.csv'),rows)
        write(self.out/(self.g+'像素探针.csv'),pulse)
        return rows,pulse
