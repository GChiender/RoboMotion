"""Off-line geometric and timing audit of frozen bypass trials."""
import numpy as np


def need(ok,why):
    if not ok:raise ValueError(why)


def schedule(t,free):
    need(t.shape==free.shape and t.size>0 and np.all(np.diff(t)==20)
         and (t%40==0).any() and np.isin(free,[0,1]).all(),'invalid range')
    use=t%40==0
    sample=t[use]
    receive=sample+np.where(sample%80==0,60,20)
    i=np.searchsorted(receive,t,'right')-1
    current=np.where(i<0,0,free[use][i]).astype(bool)
    stamp=np.where(i<0,-999,sample[i])
    veto=np.isin(t,receive[free[use]==0])
    return stamp,current,veto


def packets(t,free):
    stamp,current,veto=schedule(t,free)
    return current&~veto&(t-stamp<=100)


def inside(x,y):
    x,y=np.round(x,2),np.round(y,2)
    return (x>=-.4)&(x<=1.9)&(abs(y)<=.84)


def passes(t,start,approach):
    a=t-start
    extension=900*int(approach)
    return np.where((a>=-extension)&(a<1440),1,np.where((a>=2540-extension)&(a<3980),2,0))


def confirmed(entry,ok):
    if entry is None or entry<500:return False
    end=int(np.ceil(entry/20))
    return bool(end<=len(ok) and ok[int(entry//20)-25:end].all())


def positions(q,c,approach):
    """Unpack the world crossing from frozen anchor to each robot body frame."""
    need(q.shape==(28001,7) and np.isfinite(q).all(),'poses')
    need(c['lift']==c['shade']==-1 and c['kind']==('sudden' if c['target'] else 'empty'),'fixture')
    w,x,y,z=q[:,3:].T
    angle=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    t=np.arange(len(q))*.5
    onset=c['at']+c['start']
    seg=passes(t,onset,approach)*int(c['target'])
    live=seg>0
    lateral=np.where(t<onset+1440,t-onset-720,onset+3260-t)*c['side']*.001
    X,Y,h=c['anchor']
    world_x=X+c['distance']*np.cos(h)-lateral*np.sin(h)
    world_y=Y+c['distance']*np.sin(h)+lateral*np.cos(h)
    dX,dY=world_x-q[:,0],world_y-q[:,1]
    f=dX*np.cos(angle)+dY*np.sin(angle)
    y=dY*np.cos(angle)-dX*np.sin(angle)
    strict=live&(f>=-.40)&(f<=1.90)&(abs(y)<=.84)
    zone=live&inside(f,y)
    sector=zone|(live&(np.round(f,2)>=.64)&(np.round(f,2)<=1.9)&(abs(np.round(y,2))<=1.10))
    a,b=abs(f)-.497,abs(y)-.308
    gap=np.where(live,(np.hypot(np.maximum(a,0),np.maximum(b,0))+np.minimum(np.maximum(a,b),0)-.14)*1000,np.inf)
    return seg,zone,strict,sector,gap,f,y,(world_x,world_y,angle,live)


def starts(bits):
    return (np.flatnonzero(np.diff(np.r_[0,bits].astype(int))==1)*.5).tolist()


def authority(events,ticks):
    t=np.array([e['ms'] for e in events])
    need(t.size and t[0]==0 and (np.diff(t)>0).all() and not (t%20).any(),'event clock')
    return np.array([e['permit'] for e in events],bool)[np.searchsorted(t,ticks,'right')-1]


def overlap(occupied,enabled):
    need(occupied.shape==(40*len(enabled),),'physics clock')
    return occupied.reshape(-1,40).sum(1)*.5*enabled


def change(left,right):
    need(left.shape==right.shape and left.ndim>=2,'paired data')
    # The first changed tick is on the new decision. Never include it in the prefix.
    hit=np.flatnonzero((left!=right).reshape(len(left),-1).any(1))
    return int(hit[0]) if hit.size else None


def time(mask,grid=20):
    i=np.flatnonzero(mask)
    return int(i[0])*grid if i.size else None


def earliest(values):
    return min((k for k in values if k is not None),default=None)


def difference(a,b):
    return None if a is None or b is None else a-b


def rear_clock(q,world,rgb):
    """Reproject with 0.5 ms plant poses at true rear stamps, instead of t-20/t interpolation."""
    X,Y,heading,live=world
    stamps=np.arange(200,28001,200)-8
    t=stamps[live[stamps]]
    i=(t+8)//200
    dx=X[t]-q[t,0]
    dy=Y[t]-q[t,1]
    z=-(dx*np.cos(heading[t])+dy*np.sin(heading[t]))-.30
    b=dy*np.cos(heading[t])-dx*np.sin(heading[t])
    f=48/np.tan(np.deg2rad(59))/np.maximum(z,.10)
    u=48+f*b
    w=np.minimum(95,np.trunc(u+.14*f))-np.maximum(0,np.trunc(u-.14*f))+1
    h=np.minimum(53,np.trunc(27+.23*f))-np.maximum(0,np.trunc(27-.23*f))+1
    count=np.maximum(0,w)*np.maximum(0,h)*(z>.10)
    obs=(rgb[2*i+1,:,:,0]==214).sum((1,2))
    return len(t),int((count!=obs).sum()),int(((count>=9)!=(obs>=9)).sum())
