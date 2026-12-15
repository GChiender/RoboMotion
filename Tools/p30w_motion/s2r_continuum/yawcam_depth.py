"""Project to the late frame after spatially held-out depth from the early two."""
import numpy as np
from .yawcam import cells_median,unit_check

def proj(b,x):
    return x-b*np.sum(b*x,axis=2,keepdims=True)

def depths(a,b,t,weights=None):
    if len(t)!=len(b):raise ValueError('unpaired')
    # min sum_j w_ij ||P_ij (a_i + s_i t_j)||^2, P_ij = I - b_ij b_ij^T
    y=proj(b,t[:,None,:])
    x=proj(b,a[None,:])
    w=1. if weights is None else weights[...,None]
    den=np.sum(w*y*y,axis=(0,2))
    num=np.sum(-w*x*y,axis=(0,2))
    rho=np.maximum(0,np.divide(num,den,out=np.zeros_like(den),where=den>1.e-18))
    # A direction predicting negative range in any training view cannot explain the scene.
    cos=np.sum(b*(a[None]+rho[None,:,None]*t[:,None,:]),axis=2)
    rho[np.min(cos,axis=0)<=0]=0
    return rho

def estimate(a,b):
    rho=np.ones(len(a))
    w=np.ones((len(b),len(a)))
    p=np.eye(3)-b[...,None]*b[...,None,:]
    for _ in range(18):
        gram=np.sum((w*rho**2)[:,:,None,None]*p,axis=1)
        rhs=-(w*rho)[...,None]*proj(b,a[None])
        t=np.linalg.solve(gram+1.e-12*np.eye(3),np.sum(rhs,axis=1)[...,None])[...,0]
        rho=depths(a,b,t,w)
        scale=np.sqrt(np.mean(rho**2))
        if scale<1.e-12:return np.zeros((len(b),3))
        rho/=scale
        t*=scale
        error=np.linalg.norm(proj(b,a[None]+rho[None,:,None]*t[:,None,:]),axis=2)
        w=1/np.maximum(.002,error)
    return t

def predict(a,b,t):
    if len(b)!=2 or len(t)!=3:raise ValueError('only earlier observations')
    rho=depths(a,b,t[:2])
    v=a+rho[:,None]*t[2]
    scale=np.linalg.norm(v,axis=1)
    if np.any(scale<1.e-12):raise ValueError('collapsed ray')
    return v/scale[:,None]

def multi(a,b,cells):
    if len(a)<18 or len(cells)!=len(a) or b.shape!=(3,*a.shape):raise ValueError('points')
    unit_check(a)
    for x in b:unit_check(x)
    color=(cells%8+cells//8)%2
    angles=np.empty(len(a))
    zero=behind=0
    for k in (0,1):
        tr=color==k
        if tr.sum()<8 or len(np.unique(cells[tr]))<6:raise ValueError('distribution')
        t=estimate(a[tr],b[:,tr])
        pred=predict(a[~tr],b[:2,~tr],t)
        c=np.sum(pred*b[2,~tr],axis=1)
        zero+=np.sum(depths(a[~tr],b[:2,~tr],t[:2])==0)
        behind+=np.sum(c<=0)
        angles[~tr]=np.degrees(np.arccos(np.clip(c,-1.,1.)))
    return float(cells_median(angles[None],cells)[0]),int(zero),int(behind)
