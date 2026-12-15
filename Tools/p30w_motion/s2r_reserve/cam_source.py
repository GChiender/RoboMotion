"""Extract track coordinates only. Every native JPEG is authenticated at decode."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,gzip,json,hashlib,sys
import cv2
import numpy as np
from s2r_transfer.sessions import decode
from s2r_drift.parallax_run import track
from s2r_visibility.stamp_data import V,SESSIONS,segment,sha,require,table,write

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
OLD=V/'交付余量01/stamp'
TRAIN=('D1',)
TEST=('D0','D2','C1','C2','C3','C4','C5','C6','C7')
CAMS=('video0','video2')
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_reserve/cam'
SOURCES={'依据.json':'6a1aaf3545cf7e6b13d4659985acb08b5affab15d97730d0a7b9692813bc41f7',
         '原帧.csv':'1f143b0507159d695ba79c92d610614456dc388ecd334578a94ad6d8f7e3575d',
         '惯导.csv':'d9d55ae18d7794d6bd2ef74d9d42a29d73a7d35270fcdb744c986180083ddc06',
         '积分.csv':'096bb894eddd1ecdc9b5e904eef5a16f9a7f7d949a376208343d50d97419e5cb'}


def load(path):
    with path.open() as f:return list(csv.DictReader(f))


def im(r):
    name=r['event'][0];cam=r['camera'];part=int(r['segment'])
    path=SESSIONS[name]/'同步影像'/cam/f'{part:07d}.mjpg'
    meta=segment(name,cam,part)[int(r['idx'])]
    require(not path.is_symlink() and path.resolve()==path and int(r['seq'])==meta['sequence']
            and int(r['board_ns'])==meta['board_unix_ns'],'source')
    with path.open('rb') as f:
        f.seek(meta['offset_bytes'])
        blob=f.read(meta['length_bytes'])
    require(hashlib.sha256(blob).hexdigest()==r['sha256'],'changed JPEG')
    grey=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    require(grey.shape==(360,640),'shape')
    return grey


def observe(job):
    event,cam,seq=job
    data=[]
    meta=[]
    mask=np.zeros((360,640),np.uint8)
    mask[16:339,16:624]=255
    for i,r in enumerate(seq):
        b=im(r)
        if i>0:
            x=cv2.goodFeaturesToTrack(a,520,.005,5.,mask=mask,blockSize=5).reshape(-1,2)
            y,ok,dist=track(a,b,x,float(r['dx'])*2)
            px=x[ok];py=y[ok]
            centers=(px+py)/2
            groups=(centers[:,1]//60)*8+(centers[:,0]//80)
            slots=np.zeros(48,dtype=int);sel=[]
            for j,k in enumerate(groups.astype(int)):
                if slots[k]<3:
                    sel.append(j);slots[k]+=1
            data.append(np.c_[np.full(len(sel),i-1),px[sel],py[sel]])
            meta.append(dict(event=event,camera=cam,seq=int(r['seq']),interval=i-1,begin_ns=seq[i-1]['board_ns'],
                end_ns=r['board_ns'],dx_prior=r['visual_deg'],points=len(x),closed=len(px),selected=len(sel),
                cells=np.count_nonzero(slots),median_closure=float(np.median(dist[ok])),sha_begin=seq[i-1]['sha256'],sha_end=r['sha256']))
        a=b
    return event+cam,np.vstack(data),meta


def gyro(keys):
    source=json.loads((OLD/'依据.json').read_text())
    records=[s for s in load(OLD/'惯导.csv') if s['event'] in keys]
    tab={}
    npz=V.parent/'备份/全场母源.npz'
    require(sha(npz)==source['sources']['备份/全场母源.npz'],'raw D')
    with np.load(npz) as z:
        t=z['raw_imu_send_ns'];w=z['raw_imu'][:,3:6]
        for r in records:
            if r['event'].startswith('D'):
                stamp=int(r['board_ns'])
                j=np.searchsorted(t,stamp)
                require(t[j]==stamp,'board time')
                tab[stamp]=w[j]
    need={int(r['board_ns']) for r in records if r['event'].startswith('C')}
    if need:
        for name,spec in source['raw_C'].items():
            f=SESSIONS['C']/'raw'/name
            require(sha(f)==spec['sha256'],'C source')
            with gzip.open(f,'rb') as fp:
                for b in fp:
                    if b'"latentos/imu"' not in b:continue
                    _,_,topic,raw=json.loads(b)
                    if topic!='latentos/imu':continue
                    t,v=decode('imu',bytes.fromhex(raw))
                    if t in need:
                        require(t not in tab,'duplicate gyro')
                        tab[t]=v[3:6]
    out=[]
    for r in records:
        t=int(r['board_ns'])
        wx,wy,wz=tab[t]
        require(wz==float(r['wz']),'wz changed')
        out.append(dict(event=r['event'],board_ns=t,wx=wx,wy=wy,wz=wz))
    return out


def acquire(dest,part):
    keys=TRAIN if part=='development' else TEST
    for name,h in SOURCES.items():require(sha(OLD/name)==h,'previous source')
    rows=[r for r in load(OLD/'原帧.csv') if r['event'] in keys]
    jobs=[(e,c,[r for r in rows if r['event']==e and r['camera']==c])for e in keys for c in CAMS]
    require(len({r['sha256'] for r in rows})==len(rows),'duplicate')
    dest.mkdir()
    with ThreadPoolExecutor(2) as workers:
        chunks=list(workers.map(observe,jobs))
    tracks={k:v for k,v,_ in chunks}
    meta=[x for _,_,v in chunks for x in v]
    table(dest/'帧间.csv',meta)
    table(dest/'三轴.csv',gyro(keys))
    np.savez_compressed(dest/'角点.npz',**tracks)
    print(part,len(rows),len(meta),sum(r['selected']for r in meta),min(r['selected']for r in meta),flush=True)


if __name__=='__main__':
    stage=sys.argv[2]
    require(stage in ('development','review'),'subset')
    acquire(Path(sys.argv[1]),stage)
