import json,dual,sys
import numpy as np
from pathlib import Path
from yaw import NS,MS
r=json.load(open('dual_real.json'));p=Path(r['source']); start=r['start_mono_ns']
window=(start+451*NS,start+515*NS)
cmd=r['direct']['turns']
(_,_,_,_),_,(ah,a,x,y,z)=dual.load(p,window)
(h,t,w,gg),raw,_=dual.load(p/'定向遥测实录',window,True)
b0=cmd[1]['command_board_ns'][0]
elapsed=lambda b:(b-b0)/NS+cmd[1]['offset_s'][0]
stamp=lambda s:b0+int((s-cmd[1]['offset_s'][0])*NS)
tm=elapsed(t)
angles=np.degrees(np.unwrap(w)); angles-=np.median(angles[tm<454])
if __name__=='__main__':
    q=(x!=0)|(y!=0)
    print([(round(float(u),3),round(xx,2),round(yy,2)) for u,xx,yy in zip(elapsed(a[q]),x[q],y[q])])
    for begin,end in [(459,463.75),(472.5,474.25),(484.5,488.25),(497.,499.25),(509.,512.)]:
        for j in np.arange(begin,end,.125):
            m=(tm>=j)&(tm<j+.125)
            print('%7.3f  %9.3f   %6.3f   %6.3f'%(j,float(np.mean(angles[m])),np.mean(gg[m]),np.max(abs(gg[m]))))
