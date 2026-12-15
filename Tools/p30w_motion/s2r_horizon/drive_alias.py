"""Retrospective diagnostic. Lags ±5 are only explanatory variables, never forecasts."""
from pathlib import Path
import sys
import numpy as np
from .drive_clock import peak
from .drive_run import c


def coefficient(x,y,j):
    if x.ndim!=2 or x.shape[1]!=16 or y.shape!=(len(x),7,16)or len(x)<38 or not 0<=j<16:
        raise ValueError('support')
    direct=np.lib.stride_tricks.sliding_window_view(x[:,j],11)
    nuisance=np.delete(x[5:-5],j,axis=1)
    data=np.c_[direct,nuisance,np.ones(len(direct))]
    if np.linalg.matrix_rank(data)!=27:raise ValueError('rank')
    b=np.linalg.pinv(data)
    coef=(b@y[5:-5,:,j])[:11]
    remaining=1/(np.linalg.norm(b[5])*np.linalg.norm(direct[:,5]-direct[:,5].mean()))
    for shift in (-1,1):
        reordered=np.c_[np.roll(direct,shift,axis=1),data[:,11:]]
        moved=np.linalg.lstsq(reordered,y[5:-5,:,j],rcond=None)[0][:11]
        np.testing.assert_allclose(moved,np.roll(coef,shift,axis=0),atol=1.e-10,rtol=1.e-10)
    return coef,remaining,np.linalg.cond(data/np.linalg.norm(data,axis=0))


def run(src,out):
    t=c.read(src/'时序峰值.csv')
    rows=[]
    with np.load(src/'输入差分.npz')as z:
        for i,record in enumerate(t):
            tag=record['segment']
            x,y=z[tag+'_delta'],z[tag+'_y']
            k=int(record['projection_slot'])
            a,rem,cond=coefficient(x,y,i%16)
            own=a[5,k]
            rest=np.max(abs(np.delete(a[:,k],5)))
            best=np.argmax(abs(a[:,k]))
            rows.append(dict(segment=tag,axis=record['axis'],offset=k,n=len(x)-10,
                residual_excitation=rem,condition=cond,current=own,other_max=rest,
                main_lag=int(best)-5,strong=int(own>rest),
                residual_slot=peak(a[5]),plus1_permutation=int((best+1)%11)-5,
                minus1_permutation=int((best-1)%11)-5,
                **{'lag_'+str(m):a[m,k]for m in range(11)}))
    print(len(rows),sum(r['strong']for r in rows),sum(r['residual_slot']==r['offset']for r in rows),
          min(r['residual_excitation']for r in rows),max(r['condition']for r in rows))
    c.csv_out(out/'邻拍复核.csv',rows)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
