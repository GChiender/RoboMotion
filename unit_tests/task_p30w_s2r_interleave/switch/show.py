from s2r_interleave.switch import *
from pathlib import Path
for p in sorted((Path(__file__).parent/'work').glob('*.npz')):
 d=dict(np.load(p));it=d['it'];jt=d['jt']
 print(p.name)
 err=d['model']-d['obs']
 de=np.diff(err,prepend=err[0])
 integ=np.degrees(steps(it,yaw_rate(d['sq'],d['sg'])-yaw_rate(d['q'],d['g'])))
 x=sides(d['sv']-d['v']);u=sides(d['sdesired']-d['desired'])
 print('phase sum gyro Zbias left right turn turncmd follow')
 for n,k,l,h in phases(d['start'],d['end'],d['parts']):
    a=(it>=l)&(it<h)
    b=(jt>=l)&(jt<h)
    print('D'+str(n+7),k,*[round(v,4) for v in (de[a].sum(),integ[a].sum(),(d['sg']-d['g'])[a,2].mean(),*x[b].mean(axis=0),u[b,2].mean(),(x-u)[b,2].mean())])
