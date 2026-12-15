"""Fixed wheel-only contrasts and board-domain accounting."""
import numpy as np

GRID=((20,.9),)+tuple((t,d) for t in (5,20,80) for d in (.5,.9,.99)
                      if (t,d)!=(20,.9))+((10,.9),(40,.9))
BANDS=('DC','5_20','25_60','65_250')


def require(ok,why):
    if not ok:raise ValueError(why)


def set_loss(model,ids,values):
    require(values in GRID and len(ids)==len(set(ids))==4 and
            0<=min(ids)<=max(ids)<len(model.dof_solref),'wheel settings')
    require(np.all(model.dof_solref[ids]==[.02,1.]) and
            np.all(model.dof_solimp[ids]==[.9,.95,.001,.5,2.]) and
            np.all(model.dof_frictionloss[ids]==1.5),'model mismatch')
    t,d=values
    model.dof_solref[ids,0]=t*.001
    model.dof_solimp[ids,:2]=[d,max(.95,d)]


def choose(rows,cases):
    require(set(cases)<=set(('D1L','D1R','CL2','CR1')) and len(cases)>=3,'development')
    require(all(r['group']=='dev' and not r['given'] and np.isfinite(r['wheel'])
                and r['wheel']>=0 for r in rows),'prediction only')
    vals={(r['case'],r['slot']):r['wheel'] for r in rows}
    slots=range(len(GRID))
    require(len(vals)==len(rows) and set(vals)=={(k,i) for k in cases for i in slots},'grid')
    return min(slots,key=lambda i:sum(vals[k,i] for k in cases))


def bands(x,y):
    require(x.shape==y.shape==(100,) and np.all(np.isfinite(x+y)),'window')
    a,b=np.fft.rfft(x,norm='forward'),np.fft.rfft(y,norm='forward')
    cross=(a*b.conj()).real
    cross[1:-1]*=2
    result=[cross[0],cross[1:5].sum(),cross[5:13].sum(),cross[13:].sum()]
    require(abs(sum(result)-(x*y).mean())<1e-10,'parseval')
    return result


def position(t,q,v):
    dt=np.diff(t)*1e-9
    require(len(t)==len(q)==len(v)>1 and np.all((dt>0)&(dt<=.004))
            and np.all(np.isfinite(q+v)),'time support')
    if np.any(abs(q)>=12.49):return None
    return q[-1]-q[0],dt@((v[1:]+v[:-1])/2)


def cosine(x,y):
    return x.ravel()@y.ravel()/(np.linalg.norm(x)*np.linalg.norm(y))
