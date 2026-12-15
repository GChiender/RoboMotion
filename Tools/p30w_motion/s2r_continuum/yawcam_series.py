"""Compare first negative-time frame to third after switching, holding each point's depth."""
import numpy as np
from s2r_passage.ground_eyes import track,MS,cv2
from s2r_reserve.cam_math import mount,ray
from .yawcam_depth import multi

def series(grey,side,p):
    a=grey[0]
    mask=np.zeros_like(a)
    mask[16:339,16:624]=255
    corners=cv2.goodFeaturesToTrack(a,520,.005,5.,mask=mask,blockSize=5)
    if corners is None:return dict(status='empty'),None
    x=corners.reshape(-1,2)
    results=[track(a,image,x,0.) for image in grey[1:4]]
    ok=np.all([q[1] for q in results],axis=0)
    pts=x[ok]
    cells=(pts[:,0]//80+8*(pts[:,1]//60)).astype(int)
    keep=np.array([i for i,c in enumerate(cells) if (cells[:i]==c).sum()<3],dtype=int)
    pts=pts[keep]
    cells=cells[keep]
    desc=dict(found=len(corners),matched=ok.sum(),tracks=len(keep),cells=len(set(cells)))
    if len(pts)<18 or np.any(np.ptp(pts,axis=0)<[180,70]):return dict(**desc,status='few'),None
    f,k,u,v,w,_,_=p
    m=mount(side,[u,v,w])
    first=ray(pts,f,k)@m
    rest=np.array([ray(q[0][ok][keep],f,k)@m for q in results])
    try:multi(first,rest,cells)
    except ValueError as e:
        if str(e)!='distribution':raise
        return dict(**desc,status=str(e)),None
    return dict(**desc,status='ok'),(first,rest,cells)

def validate(tag,fs,grey,model,data,trajectory):
    desc,features=series(grey,tag['camera'],model)
    for shift in [0,-20,-10,10,20]:
        row=dict(**tag,shift=shift,a=fs[0]['seq'],b=fs[3]['seq'],start_ms=fs[0]['relative_ms']+shift,
                 end_ms=fs[3]['relative_ms']+shift,**desc)
        if features is not None:
            try:
                maps=[trajectory(data,fs[0]['t']+shift*MS,x['t']+shift*MS)[2] for x in fs[1:4]]
            except ValueError as e:
                if str(e)!='time bounds':raise
                row['status']='clock_bounds'
                yield row
                continue
            first,b,cells=features
            for name in ['real','yaw','sim','static']:
                rays=b if name=='static' else np.array([y@H[name].T for H,y in zip(maps,b,strict=True)])
                angle,nzero,behind=multi(first,rays,cells)
                row[name]=angle
                row[name+'_infinite']=nzero
                row[name+'_behind']=behind
            row['sim_margin']=row['sim']-row['real']
            row['yaw_margin']=row['yaw']-row['real']
        yield row
