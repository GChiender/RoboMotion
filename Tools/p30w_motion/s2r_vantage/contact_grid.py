"""Frozen contrasts for P30W, no hardware or policy updates."""
import numpy as np
from s2r_detour.drive_fit import require


def effective(model,wheels,mu):
    require(len(set(wheels))==len(wheels)==4 and min(wheels)>0,'wheel ids')
    require(model.geom_friction[0,0]<=mu<=.9,'floor friction')
    model.geom_friction[wheels,0]=mu
    return np.maximum(model.geom_friction[0,0],model.geom_friction[wheels,0])


BASE=(.7,1.5)
GRID=(BASE,*[(mu,f) for mu in (.5,.7,.9) for f in (0.,.75,1.5) if (mu,f)!=BASE],(.6,1.5),(.8,1.5),(.7,1.25))


def best(rows,names):
    require(all(r['group']=='dev' and not r['given'] and not r['clip'] and
                np.isfinite(r['wheel']) and r['wheel']>=0 for r in rows),'development only')
    values={(r['case'],r['mu'],r['friction']):r['wheel'] for r in rows}
    require(len(values)==len(rows) and set(values)=={(k,*m) for k in names for m in GRID},'coverage')
    return min(GRID,key=lambda m:np.mean([values[k,*m] for k in names]))


def shape(a,b):
    mat=np.column_stack([np.ravel(a),np.ravel(b)])
    require(mat.shape[0]>=2 and np.all(np.isfinite(mat)),'matrix')
    sv=np.linalg.svd(mat,compute_uv=False)
    rank=int(np.linalg.matrix_rank(mat))
    left,right=np.linalg.norm(mat,axis=0)
    return dict(n=len(mat),rms_mu=left/np.sqrt(len(mat)),rms_F=right/np.sqrt(len(mat)),
                cosine=(mat[:,0]@mat[:,1])/(left*right) if left*right>0 else None,
                condition=sv[0]/sv[1] if rank==2 else None,rank=rank)


def cone(force,mu):
    normal,x,y=force[:3]
    shear=np.hypot(x,y)
    require(normal>=0 and mu>0 and shear<=normal*mu+1e-6,'friction cone')
    return shear/(normal*mu) if normal>1e-5 else 0.


def matrix(values,step_mu,step_loss):
    """Normalize central mu and backward F secants to 0.1 and 0.25 Nm."""
    require(step_mu in (.1,.2) and step_loss in (.25,.75),'unsupported increment')
    lo,hi=round(.7-step_mu,1),round(.7+step_mu,1)
    a=(values[hi,1.5]-values[lo,1.5])*(.1/(2*step_mu))
    b=(values[BASE]-values[.7,1.5-step_loss])*(.25/step_loss)
    return a,b


def interaction(values,mu):
    require(mu in (.5,.9),'corner')
    return values[mu,0.]-values[mu,1.5]-values[.7,0.]+values[BASE]


def expanded(moment,effort,velocity,dv,vmin,vmax,friction):
    require(vmin<=vmax and 0<=friction<=1.5,'physical bounds')
    centers=[moment-arm*dv-scale*effort+beta*velocity for arm in (0.,.018)
             for scale in (.95,1.05) for beta in (0.,1.)]
    return min(centers)-(0. if vmin>.05 else friction),max(centers)+(0. if vmax<-.05 else friction)


def settings():
    return [(*z,3.) for z in GRID]+[(*BASE,x) for x in (1.,10.,30.,100.)]
