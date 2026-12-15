"""Score only archived D cameras. Image-only matches, frozen intrinsics. No images written."""
from functools import lru_cache
import csv,hashlib,tempfile,sys,io
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from s2r_reserve.cam_math import CENTER,mount,ray
from s2r_scenecam.intrinsic_math import project
from .spin_run import ROOT,SIM,SESSION,INPUTS,digest,require,TESTS
from .ray import rays_after,reciprocal,frontier
MS=1_000_000
HERE=TESTS/'task_p30w_s2r_rate/ray'
SOURCES={SIM/'视觉/图像交付核对01/原片.csv':'15f3fc676b4a97f0484fe24704fa9b3d99db3d6b48ed402afbad61cd40177280',
         SIM/'视觉/双摄场景01/intrinsic/正式/视场.csv':'898dd0cd32ce791e133f9bc58182bf5c67e141f50f30deacca0506c00c29ba76',
         **dict(list(INPUTS.items())[:2])}
FEED=ROOT/'P30W_运动采集'/SESSION/'同步影像'
MODES=['old','yaw','full','nominal','plus11','predict20','inverse']
def read(src):
    with src.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

class Reader:
    def __init__(self,camera):
        self.camera=camera
        ledger,intrinsics,master,part=SOURCES
        self.rows=[r for r in read(ledger) if r['camera']==camera]
        require([int(r['seq']) for r in self.rows]==list(range(5301)),'missing frames')
        self.board=np.array([int(r['board_ns']) for r in self.rows])
        cfg,=[r for r in read(intrinsics) if (r['camera'],r['model'],r['part'])==(camera,'mount','all')]
        self.f,self.k=map(float,(cfg['f640'],cfg['k']))
        self.m=mount(camera,[float(cfg[k+'_deg']) for k in ['right','down','axis']])
        self.flat=mount(camera,[0.,0.,0.])
        with np.load(master,allow_pickle=False) as a,np.load(part,allow_pickle=False) as b:
            self.windows=b['turn_command_board_ns']
            self.t=a['raw_imu_send_ns']
            self.imu=a['raw_imu']
            require(np.array_equal(self.board[b[camera+'_sequence']],b[camera+'_board_ns']),'board anchors')
        self.detector=cv2.SIFT_create(nfeatures=500)
        self.history={}

    @lru_cache(maxsize=4)
    def sift(self,i):
        row=self.rows[i]
        p=FEED/self.camera/f"{int(row['segment']):07d}.mjpg"
        require(p.resolve()==p,'real source')
        with p.open('rb') as stream:
            stream.seek(int(row['offset']))
            b=stream.read(int(row['length']))
        require(hashlib.sha256(b).hexdigest()==row['sha256'],'original frame')
        im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
        require(im.shape==(360,640),'frame shape')
        kp,z=self.detector.detectAndCompute(im,None)
        self.history[i]=dict(camera=self.camera,seq=i,sha256=row['sha256'],board_ns=int(self.board[i]),features=len(kp))
        return np.array([a.pt for a in kp]),z

    def correspondences(self,i,j):
        a,x=self.sift(i)
        b,y=self.sift(j)
        if min(len(a),len(b))<2:
            return np.zeros((0,2)),np.zeros((0,2))
        match=cv2.BFMatcher(cv2.NORM_L2)
        def candidates(u,v):
            return [(p.trainIdx,p.distance,q.distance) for p,q in match.knnMatch(u,v,k=2)]
        pairs=reciprocal(candidates(x,y),candidates(y,x))
        indices=np.array(pairs,dtype='i8').reshape(-1,2)
        return a[indices[:,0]],b[indices[:,1]]

    def pose(self,at):
        i=self.t.searchsorted(at)-1
        require(0<=i<len(self.t)-1,'pose end')
        q,p=self.imu[i:i+2,6:]
        alpha=float(at-self.t[i])/(self.t[i+1]-self.t[i])
        return Rotation.from_quat(q*(1-alpha)+alpha*(p if q@p>=0 else -p)).as_matrix()

    def trial(self,i,j,label,group):
        x,y=self.correspondences(i,j)
        a,b=map(int,self.board[[i,j]])
        sub=self.t[self.t.searchsorted(a)-1:self.t.searchsorted(b+11*MS)+1]
        require(np.max(np.diff(sub))<=10*MS and len(sub)>2,'IMU gap')
        p,q=self.pose(a),self.pose(b)
        def yaw(R):
            return Rotation.from_euler('z',np.arctan2(R[1,0],R[0,0])).as_matrix()
        idx=frontier(self.t,b,20*MS)
        dt=int(b-self.t[idx])
        require(a<self.t[idx] and 20*MS<=dt<26*MS,'forecast scope')
        end=Rotation.from_quat(self.imu[idx,6:])*Rotation.from_rotvec(self.imu[idx,3:6]*(dt*1e-9))
        rays=ray(x,self.f,self.k)
        def predict(u,v,m):
            return project(rays_after(rays,u,v,m),self.f,self.k)
        results=[x,predict(yaw(p),yaw(q),self.m),predict(p,q,self.m),predict(p,q,self.flat),
            predict(self.pose(a+11*MS),self.pose(b+11*MS),self.m),predict(p,end.as_matrix(),self.m),predict(q,p,self.m)]
        valid=np.isfinite(np.stack(results)).all(axis=(0,2))
        n=int(valid.sum())
        summary=dict(camera=self.camera,window=label,group=group,seq=int(i),next_seq=int(j),
                dt_ns=b-a,horizon_ns=dt,matches=len(x),common=n,supported=int(n>=8))
        for k,z in zip(MODES,results):
            residual=np.linalg.norm(z[valid]-y[valid],axis=1)
            inside=((z[valid]>=-.5)&(z[valid]<np.array([639.5,359.5]))).all(axis=1)
            summary[k+'_med']=round(float(np.median(residual)),5) if n else None
            summary[k+'_p90']=round(float(np.percentile(residual,90)),5) if n else None
            summary[k+'_outside']=int(n-inside.sum())
            summary[k+'_missing']=int(len(x)-np.isfinite(z).all(1).sum())
        return summary

def measure():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(21)
    for f,h in SOURCES.items():require(f.resolve()==f and digest(f)==h,'source '+f.name)
    evidence=[];matched=[]
    for camera in ('video0','video2'):
        reader=Reader(camera)
        for k,(a,b) in enumerate(reader.windows):
            ids=np.flatnonzero((reader.board>=a)&(reader.board<b))
            require(np.all(np.diff(ids)==1),'non-contiguous')
            for i in ids[:-2]:
                matched.append(reader.trial(int(i),int(i+2),'D'+str(k+7),'D1' if k<2 else 'D2'))
            print(camera,k+7,len(ids)-2,flush=True)
        evidence.extend(reader.history.values())
    require(len(matched)==789 and len(evidence)==805,'frame count')
    return matched,evidence

def write(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def aggregate(records):
    out=[]
    for case in ('all','D1','D2','D7','D8','D9','D10'):
        for side in ('both','video0','video2'):
            rows=[r for r in records if case in ('all',r['window'],r['group']) and side in ('both',r['camera'])]
            use=[r for r in rows if r['supported']]
            require(use,'no visual support')
            med={m:np.array([r[m+'_med'] for r in use]) for m in MODES}
            for m,v in med.items():
                out.append(dict(case=case,camera=side,method=m,frames=len(rows),scored=len(use),
                    features=sum(r['matches'] for r in rows),common=sum(r['common'] for r in rows),
                    scored_points=sum(r['common'] for r in use),outside=sum(r[m+'_outside'] for r in use),
                    undefined=sum(r[m+'_missing'] for r in rows),
                    median=round(float(np.median(v)),5),p95=round(float(np.percentile(v,95)),5),
                    maximum=round(float(v.max()),5),worse_old=int(sum(v>med['old'])),
                    worse_yaw=int(sum(v>med['yaw'])),worse_full=int(sum(v>med['full'])),
                    over10px=int(sum(v>10)),over20px=int(sum(v>20))))
    return out

def combine(folder,table):
    write(folder/'汇总.csv',aggregate(table))
    records=[r for r in table if not r['supported'] or r['full_med']>10 or r['full_med']>r['old_med']]
    for g in ('D1','D2'):
        for c in ('video2','video0'):
            group=[r for r in table if r['group']==g and r['camera']==c and r['supported']]
            for q in sorted(group,key=lambda r:r['full_med']-r['yaw_med'],reverse=True)[:5]:
                if q not in records:records.append(q)
    write(folder/'反例.csv',records)
    write(folder/'输入.csv',[dict(path=str(f),sha256=h) for f,h in SOURCES.items()])

def generate(path):
    table,evidence=measure()
    path.mkdir()
    write(path/'帧对.csv',table)
    write(path/'帧号.csv',evidence)
    combine(path,table)

def main(arg):
    if arg=='verify':
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp)/'recreate'
            generate(temp)
            for p in temp.iterdir():
                require(digest(p)==digest(HERE/'正式'/p.name),p.name)
            print('MATCH 5 tables, 805 JPEG, 789 intervals')
    else:generate(Path(arg))

if __name__=='__main__':main(sys.argv[1])
