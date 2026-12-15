from pathlib import Path
import sys,csv
import numpy as np

def rows(p,name):
    with (p/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def subset(data,**kw):
    return [r for r in data if all(r[k]==str(v) for k,v in kw.items())]

def item(data,**kw):
    r,=subset(data,**kw)
    return r

def metrics(data,*fields):
    return [round(np.mean([float(r[k])**2 for r in data])**.5,5) for k in fields]

def inspect(p):
    for name,receipt in [('各轴','时刻'),('补查各轴','预跑与关节')]:
        v=rows(p,name)
        s=rows(p,receipt)
        for frame in ('mix','gap120'):
            rows0=subset(v,frame=frame)
            for mode in dict.fromkeys(r['mode'] for r in rows0):
                records=subset(s,mode=mode,frame=frame)
                t=subset(rows0,mode=mode)
                output=[]
                for horizon,n in [('40',['wheel','gyro']),('480',['tilt','yaw']),('2000',['tilt']),('full',['hip','wheel','tilt','yaw','yaw_end'])]:
                    full=subset(t,horizon=horizon)
                    output.extend(metrics(full,*n))
                print(frame,mode,*output,'hits',sum(bool(r['contact_ms']) for r in records))
    r=rows(p,'越线')
    for f in ('mix','gap120'):
        for c in ('CL2','CL3','CR1','CR2'):
            print(f,c,end=' ')
            for z in (.5,1.,1.5):
                v=subset(r,frame=f,clip=c,mode='off',scale=z)
                e=min((float(x['persistent_ms']),x['signal'],x['axis']) for x in v if x['persistent_ms'])
                print(round(e[0]),e[1],e[2],end=' ')
            print()
if __name__=='__main__':inspect(Path(sys.argv[1]))
