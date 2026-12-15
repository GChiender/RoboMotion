from s2r_interleave.switch import *
from pathlib import Path
for p in sorted((Path(__file__).parent/'work').glob('*.npz')):
 d=dict(np.load(p));it=d['it'];jt=d['jt'];mt=d['mt']
 print(p.name)
 for i,(on,t) in enumerate(d['parts']):
    end=d['parts'][i+1,0] if i<3 else d['end']
    m=(mt>=t)&(mt<end)
    b=(it>=t)&(it<end)
    print(i+7,'span',(end-t)*1e-9)
    for k,obs in [('raw','obs'),('mit','model')]:
        a=d[k][m,12:]
        print(k,'kd switches',np.unique(a[:,:,4],axis=0),'entry',np.round(a[0,:,1],3))
        for key,mask in [('kd5',np.all(a[:,:,4]==5,axis=1)),('zero',np.all(a[:,:,1]==0,axis=1))]:
            idx=np.flatnonzero(mask)
            if len(idx):
                dtime=mt[m][idx[0]];delay=(dtime-t)/1e6
                angle=d[obs][b];q=it[b].searchsorted(dtime)
                print(key,delay,'remain',angle[-1]-angle[q] if q<len(angle) else 0.)
            else:print(key,'missing')
