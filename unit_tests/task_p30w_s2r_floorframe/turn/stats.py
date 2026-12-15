from pathlib import Path
import csv,sys
import numpy as np

def load(p,f):
    with (p/(f+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def picks(data,**keys):
    return [r for r in data if all(r[k]==str(v) for k,v in keys.items())]
def only(data,**keys):
    r,=picks(data,**keys)
    return r
def summary(p):
    rows=load(p,'分组')
    fields=['hip','leg8','wheel','gyro','tilt','yaw','yaw_end','dv_xy','dv_z']
    for shift in (0,-1,-2):
        print('grid',shift,fields,'over','all_ok')
        for r in picks(rows,shift=shift,cohort='all',ms=480 if shift!=-2 else -1):
            print(r['arm'],*(round(float(r[k]),5) for k in fields),r['over'],r['all_ok'])
    for key in ('all','left','right','CL2','CL3','CR1','CR2'):
        print(key,'%, hip wheel gyro tilt')
        for shift in ((0,150,300,450) if key in ('all','left','right') else (0,)):
            def item(a):return only(rows,shift=shift,cohort=key,ms=480,arm=a)
            def delta(a):return '/'.join('%+.1f'%((float(item(a)[k])/float(item('gap120')[k])-1)*100)
                                           for k in ['hip','wheel','gyro','tilt'])
            print(shift,*[a+' '+delta(a) for a in ('half','mix','smooth','mix55')])
    axes=load(p,'各轴')
    for arm in ('gap120','half','mix','smooth','mix55'):
        x=picks(axes,arm=arm,shift=0,ms=480)
        print(arm,*[f"{r['axis']}={float(r['rmse']):.4f}" for r in x if float(r['rmse'])>float(r['limit'])])
if __name__=='__main__':summary(Path(sys.argv[1]))
