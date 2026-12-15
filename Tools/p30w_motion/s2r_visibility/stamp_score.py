"""Estimate relative optical phase versus observed gyro. No absolute exposure claim."""
import csv, sys
from pathlib import Path
import numpy as np
from s2r_initial.optic import table
from .stamp import transfer,curve,nomination,Gyro,MS,GRID,require

def records(root,table):
    with (root/(table+'.csv')).open() as f:return list(csv.DictReader(f))


def run(src,dest):
    events=records(src,'片段');imu=records(src,'惯导');raw=records(src,'原帧')
    delays=[]; summary=[]; curves=[];paired=[]
    bank={}
    cams=('video0','video2')
    for row in events:
        k=row['event']
        g=[r for r in imu if r['event']==k]
        t=np.array([int(x['board_ns']) for x in g])
        w=np.degrees([float(x['wz'])for x in g])
        gyro=Gyro(t,w)
        c={}
        for cam in cams:
            f=[r for r in raw if r['event']==k and r['camera']==cam]
            extract=lambda col:np.array([int(r[col]) for r in f])
            seq=extract('seq');b=extract('board_ns');dq=extract('dequeue_ns');u=extract('uncertainty_ns')
            require(len(seq)>1,'no images')
            transfer(seq,b,dq)
            c[cam]={int(i):(x,y) for i,x,y in zip(seq,b,u)}
            x=np.array([float(r['visual_deg']) for r in f[1:]])
            ok=(extract('blocks')[1:]>=3)&(np.diff(b)<=120*MS)
            y=curve(t,w,b[:-1],b[1:])
            ref=gyro.integrate((b+dq)[:-1],(b+dq)[1:])
            for i,number in enumerate(seq[1:]):
                delays.append(dict(event=k,camera=cam,seq=number,ok=int(ok[i]),gyro_zero_deg=y[150,i],
                    gyro_locked_deg=y[161,i],gyro_late70_deg=y[220,i],gyro_dequeue_deg=ref[i],visual_deg=x[i],
                    age_ns=dq[i+1],nominal_ns=dq[i+1]-11*MS))
            bank[k,cam]=y[:,ok],x[ok],ref[ok],len(ok)
        for i in sorted(c[cams[0]].keys() & c[cams[1]].keys()):
            a,da=c[cams[0]][i];b,db=c[cams[1]][i]
            paired.append(dict(event=k,seq=i,difference_ns=a-b,upper_ns=abs(a-b)+da+db,within=int(abs(a-b)+da+db<=10*MS)))
    subsets={r['event']:[r['event']] for r in events}
    for name in ('C','D'):
        members=[k for k in subsets if k.startswith(name) and len(k)==2]
        subsets[name]=members
        for ev in members:subsets[name+'-omit-'+ev]=[k for k in members if k!=ev]
    for label,members in subsets.items():
        for q in (*cams,'both'):
            selected=[v for (k,cam),v in bank.items() if k in members and (cam==q or q=='both')]
            y=np.hstack([row[0] for row in selected]);x=np.hstack([row[1] for row in selected])
            ref=np.hstack([row[2] for row in selected]);total=sum(row[3] for row in selected)
            for scale in (False,True):
                features=nomination(y,x,scale)
                gain=max(float((ref@x)/(x@x)),0.) if scale else 1.
                summary.append(dict(event=label,camera=q,rescale=int(scale),n=len(x),total=total,**features,
                        dequeue=float(np.mean((gain*x-ref)**2)**.5),negative_sign=float(np.mean((y[161]+x)**2)**.5)))
            if label in ['C','D']:
                for shift,en in zip(GRID,np.sqrt(np.mean((y-x)**2,axis=1))):
                    curves.append(dict(session=label,camera=q,offset_ms=shift,rmse_deg=en))
    for n,rr in [('逐对',paired),('对照',summary),('积分',delays),('曲线',curves)]:table(dest/(n+'.csv'),rr)
    print('motion pairs',len(paired),'intervals',len(delays),'valid',sum(e['ok'] for e in delays))
    for r in summary:
        if not r['rescale'] and '-omit-' not in r['event']:
            print(r['event'],r['camera'],r['n'],r['total'],*(round(r[k],4) for k in ('zero','locked','late70','dequeue','best_ms','lo_ms','hi_ms')))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
