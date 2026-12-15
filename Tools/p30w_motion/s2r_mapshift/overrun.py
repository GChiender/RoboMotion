"""Exploratory checks of planar speed, including reversed travel and oscillation."""
import sys
from pathlib import Path
import numpy as np
from .source import read,HERE,require
from .score import dump
def projected(xy,axis):
    require(abs(np.linalg.norm(axis)-1)<1e-7,'axis')
    path=np.asarray(xy)@axis
    return float(np.max(np.maximum.accumulate(path)-path)),float(np.maximum(0.,-np.diff(path)).sum())

def calculate(src,row):
    site,mode=row['site'],row['mode']
    with np.load(src/'实跑'/(site+'_'+mode)/'trace.npz',allow_pickle=False) as z:
        p=z['state']
        c=z['control']
        m=z['mit']
    a=(int(row['request'])+3200)//20
    z=a+int(row['zero_ms'])//20
    k=a+int(row['sustained_ms'])//20
    require((c[z:k+1,2:5]==0.).all() and np.any(c[z-1,2:5]),'clock')
    axis=p[a,:2]-p[a-5,:2]
    require(np.linalg.norm(axis)>.001,'poor direction')
    axis/=np.linalg.norm(axis)
    xy=p[z:k+1,:2]
    ret,negative=projected(xy,axis)
    vel=p[z:k+1,7:9]
    speed=np.linalg.norm(vel,axis=1)
    j=int(np.argmax(speed))
    wheel=p[z:k+1,41:45]
    return dict(site=site,mode=mode,zero_ms=int(c[z,0]),until_ms=int(c[k,0]),post_path_mm=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()*1000,
       net_mm=np.linalg.norm(xy[-1]-xy[0])*1000,reverse_mm=1000*ret,negative_mm=1000*negative,peak_mps=speed[j],
       peak_after_zero_ms=j*20,at_zero=speed[0],later_increase=speed[j]-speed[0],signed_peak=vel[j]@axis,
       min_signed_mps=np.min(vel@axis),peak_wheel=np.max(abs(wheel)),peak_desired_wheel=np.max(abs(m[z:k+1,12:,1])))
def main():
    path=(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'评估')/'回零后.csv'
    rows=[calculate(HERE,x) for x in read(HERE/'评估/制动.csv')]
    if not path.exists():dump(path,rows)
    require(read(path)==[{k:str(v) for k,v in x.items()} for x in rows],'changed audit')
    for mode in ('drift','blind'):
        group=[x for x in rows if x['mode']==mode]
        print(mode,'n',len(group),'reverse>1mm',sum(x['reverse_mm']>1 for x in group),
              'peak later >0.01',sum(x['later_increase']>.01 for x in group))
        for name in ('post_path_mm','reverse_mm','peak_mps','peak_desired_wheel'):
            a=[x[name] for x in group]
            print(name,round(float(np.median(a)),4),max(a),group[np.argmax(a)]['site'])
        print(next(x for x in group if x['site']=='P101'))
if __name__=='__main__':main()
