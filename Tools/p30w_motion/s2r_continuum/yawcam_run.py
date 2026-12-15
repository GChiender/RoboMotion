"""Held-cell consensus on rotations constrained by measured IMU and same-command SR9."""
import json,csv,sys
from pathlib import Path
from collections import Counter
import cv2,numpy as np,scipy
from scipy.spatial.transform import Rotation,Slerp
from s2r_passage.ground_eyes import frames,quality,decode,MS,CAMS,track,camera_model,LENS,require,sha
from s2r_reserve.cam_source import OLD,SOURCES,load
from s2r_reserve.cam_math import mount,ray,estimate
from s2r_interleave.switch import yaw_rate
from .yawcam_series import validate
from .yawcam import windows,score,cells_median,hypotheses,integral,delta,segment
NAMES=('minus1_1','minus1_2','minus1_3','minus1_4','1_3','1_4')
PRIMARY=NAMES[2]
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_continuum/yawcam'
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

def table(path,rows):
    fields=dict.fromkeys(k for row in rows for k in row)
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)

def images(key,side,hold,prior):
    fs=frames(key[0],side,hold-110*MS,hold+410*MS)
    z=windows([r['t']-hold for r in fs])
    clipped=fs[z[0][0]:z[-1][1]+1]
    require(quality(clipped)=='ok' and len(clipped)==5,'clock')
    grey=[]
    for f in clipped:
        grey.append(decode(f))
        f.update(key=key,relative_ms=(f['t']-hold)/MS)
        ident=(key[0],side,f['seq'])
        f['old_digest']=int(ident in prior)
        if ident in prior:require(prior[ident]==f['sha256'],'JPEG')
    return clipped,grey

from .yawcam_match import shift as adjust,mutual

def sift_pair(g0,g1,mask):
    detector=cv2.SIFT_create()
    p,a=detector.detectAndCompute(g0,mask)
    q,b=detector.detectAndCompute(g1,mask)
    if min(len(p),len(q))<2:return None
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def neighbors(x,y):
        return [(k.trainIdx,k.distance/m.distance if m.distance>0 else 1.) for k,m in matcher.knnMatch(x,y,k=2)]
    pairs=mutual(neighbors(a,b),neighbors(b,a))
    if not pairs:return None
    ps=np.array([p[i].pt for i,j,k in pairs])
    qs=np.array([q[j].pt for i,j,k in pairs])
    return ps,qs,np.ones(len(ps),bool),None,len(p)

def registration(g0,g1,side,p,method='original'):
    mask=np.zeros_like(g0)
    mask[16:339,16:624]=255
    if method=='sift':
        result=sift_pair(g0,g1,mask)
        if result is None:return {'status':'empty'},None
        pts,y,valid,gap,found=result
    else:
        if method=='shift':g1=adjust(g0,g1)
        pts=cv2.goodFeaturesToTrack(g0,520,.005,5.,mask=mask,blockSize=5)
        if pts is None:return {'status':'empty'},None
        pts=pts.reshape(-1,2)
        found=len(pts)
        y,valid,gap=track(g0,g1,pts,0.)
    f,k,u,v,w,_,_=p
    m=mount(side,[u,v,w])
    cells=(((pts[valid]+y[valid])*.5)//[80,60]).astype(int)
    cell=cells[:,0]+8*cells[:,1]
    require(np.all((cell>=0)&(cell<48)),'outside grid')
    take=np.array([i for i,c in enumerate(cell) if (cell[:i]==c).sum()<3],dtype=int)
    x=pts[valid][take]
    y=y[valid][take]
    cell=cell[take]
    desc=dict(found=found,matched=valid.sum(),tracks=len(take),cells=len(set(cell)),
              closure_px=float(np.median(gap[valid][take])) if len(take) and gap is not None else None)
    if len(x)<18 or np.any(np.ptp(x,axis=0)<[180,70]):return dict(**desc,status='few'),None
    a=ray(x,f,k)@m
    b=ray(y,f,k)@m
    try:
        null=score(a,b,cell)
        vec=estimate(a,b,np.eye(3))
    except ValueError as e:
        if str(e) not in ('few','distribution','degenerate'):raise
        return dict(**desc,status=str(e)),None
    distribution=[]
    for parity in [0,1]:
        sub=((cell%8+cell//8)%2)==parity
        try:distribution.append(estimate(a[sub],b[sub],np.eye(3)))
        except ValueError as e:
            if str(e)!='degenerate':raise
            return dict(**desc,status='degenerate'),None
    desc.update(status='ok',ray_z=np.degrees(vec[2]),static=null,
        split_z=np.degrees(abs(distribution[0][2]-distribution[1][2])))
    return desc,(a,b,cell,Rotation.from_rotvec(vec).as_matrix())

def trajectory(raw,t0,t1):
    it=raw['it'];z=raw['imu']
    gt=raw['grid'];x=raw['x']
    jt=raw['jt'];j=raw['j']
    def at(t,q,limit):
        segment(t,q,t0,t1,limit)
        require(np.max(np.abs(np.linalg.norm(q,axis=1)-1.))<.02,'quaternion')
        return Slerp((t-t0)*1.e-9,Rotation.from_quat(q))([0,(t1-t0)*1.e-9]).as_matrix()
    real=z[:,6:]
    sim=x[:,[4,5,6,3]]
    r0,r1=at(it,real,10*MS);s0,s1=at(gt,sim,MS)
    g=integral(it,yaw_rate(real,z[:,3:6])[:,None],t0,t1,10*MS)[0]
    v=integral(gt,yaw_rate(sim,x[:,7:10])[:,None],t0,t1,MS)[0]
    measured=integral(jt,j,t0,t1,4*MS)
    predicted=integral(gt,x[:,38:42],t0,t1,MS)
    end=segment(jt,j,t0,t1,4*MS)
    ticks=np.r_[t0,jt[(jt>t0)&(jt<t1)],t1]-t0
    sx=np.column_stack([np.interp(ticks,gt-t0,c) for c in x[:,38:42].T])
    wheel=np.sqrt(np.mean((end-sx)**2,axis=0))
    rates=dict(real=delta(r0,r1),sim=delta(s0,s1),gyro=np.degrees(g),sim_rate=np.degrees(v),
        wheel_rmse=np.sqrt(np.mean(wheel**2)),wheel_count=len(end))
    return rates,r0,hypotheses(r0,r1,s0,s1),list(zip(measured,predicted,wheel))

def evaluate(tag,data,hold,x,y,desc,match,shift,axes):
    a,b=(r['t']+shift*MS for r in [x,y])
    meta=dict(**tag,shift=shift,start_ms=(a-hold)/MS,end_ms=(b-hold)/MS,
              a=x['seq'],b=y['seq'],**desc)
    try:rates,r,h,w=trajectory(data,a,b)
    except ValueError as e:
        if str(e)!='time bounds':raise
        meta['status']='clock_bounds'
        return meta,[]
    meta.update(**rates)
    wheels=[dict(**tag,shift=shift,axis=axis,real_rad=meas,sim_rad=sim,error_rad=sim-meas,rmse=rmse)
            for axis,(meas,sim,rmse) in zip(axes,w,strict=True)]
    if match is None:return meta,wheels
    first,second,cells,opt=match
    meta['optic']=delta(r,r@opt)
    for name,motion in h.items():
        rotated=first@motion
        direct=np.degrees(np.arccos(np.clip((rotated*second).sum(axis=1),-1.,1.)))
        meta[name+'_rigid']=cells_median(direct[None,:],cells)[0]
        meta[name+'_free']=score(rotated,second,cells)
    for name in ('sim','yaw'):
        meta[name+'_margin']=meta[name+'_free']-meta['real_free']
    meta['no_translation']=abs(meta['optic']-meta['sim'])-abs(meta['optic']-meta['real'])
    return meta,wheels

def run(temp,out):
    proof=json.loads((temp/'sim.json').read_text())
    records=[]
    rows=[]
    wheels=[]
    series=[]
    extra=[]
    prior=OLD/'原帧.csv'
    require(sha(prior)==SOURCES['原帧.csv'],'predecessor')
    known={(k['event'][0],k['camera'],int(k['seq'])):k['sha256'] for k in load(prior)}
    model=camera_model()
    for trial in proof['trials']:
        key=trial['key'];hold=int(trial['hold'])
        with np.load(temp/(key+'.npz')) as z:data=dict(z)
        for side in CAMS:
            fs,grey=images(key,side,hold,known)
            records.extend(fs)
            series.extend(validate(dict(key=key,camera=side,source_status=trial["status"]),fs,grey,model[side,"clock"],data,trajectory))
            for name,(i,j) in zip(NAMES,windows([r['t']-hold for r in fs]),strict=True):
                desc,fit=registration(grey[i],grey[j],side,model[side,'clock'])
                tag=dict(key=key,source_status=trial['status'],camera=side,window=name)
                if name==PRIMARY:
                    for method in ('original','shift','sift'):
                        other,points=registration(grey[i],grey[j],side,model[side,'clock'],method)
                        br,_=evaluate(tag,data,hold,fs[i],fs[j],other,points,0,proof['axes'])
                        extra.append(dict(**br,method=method,mean0=grey[i].mean(),mean1=grey[j].mean()))
                for shift in ([0,-20,-10,10,20] if name==PRIMARY else [0]):
                    row,w=evaluate(tag,data,hold,fs[i],fs[j],desc,fit,shift,proof['axes'])
                    rows.append(row);wheels.extend(w)
        print(key,Counter(r['status'] for r in rows if r['key']==key),flush=True)
    require(len(records)==len({r['sha256'] for r in records})==130 and len(rows)==260,'counts')
    out.mkdir()
    table(out/'图像.csv',records)
    require(sha(out/"图像.csv")=="487d82f866b1b2b3f284bcd34f653a7b2be94de33428b3a8f13ca23be9c10b74","changed image index")
    table(out/"亮度.csv",extra)
    table(out/"同点.csv",series)
    table(out/'同窗.csv',rows)
    table(out/'轮轴.csv',wheels)
    table(out/'回放.csv',proof.pop('trials'))
    proof.update(cv=cv2.__version__,scipy=scipy.__version__,eye_numpy=np.__version__,
        lens=sha(LENS/'模型.csv'),previous_image=sha(prior),plan=sha(HERE/'plan.md'),extension=sha(HERE/'追加.md'),brightness=sha(HERE/'亮度.md'))
    with (out/'来源.json').open('x') as fp:json.dump(proof,fp,ensure_ascii=False,indent=2)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
