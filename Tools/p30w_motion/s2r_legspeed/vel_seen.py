"""Read-only audit of the two visible updates at the start of each mode."""
from pathlib import Path
import numpy as np
from .vel_hold import MS,LEG,check,held,forecast,PREFIX
from .vel_capture import batches,read,table,TAGS,sha

def selected(t,events,guard):
    check(0<=guard<=2000 and np.all(np.diff(t)>0) and len(events)>1 and np.all(np.diff(events)>0),'guard')
    i=t.searchsorted(events-guard*1000)-1
    check(i[0]>=0 and np.max(events-t[i])<6*MS,'stale')
    return i

def trace(t,events,same,guard):
    ids=selected(t,events,guard)
    legs=same[:,LEG]
    unchanged=legs.all(1)
    last=np.maximum.accumulate(np.where(unchanged,-1,np.arange(len(unchanged))))
    left,right=ids[:2]
    check(last[left]>=0,'prior')
    ages=(events-t[last[ids]])/MS
    return dict(guard_us=guard,events=len(ids),first=events[0],second=events[1],selected_1=t[left],selected_2=t[right],
                first_repeat=int(unchanged[left]),second_repeat=int(unchanged[right]),
                between=unchanged[left:right+1].sum(),any_axis=legs[left:right+1].any(1).sum(),
                at_events=unchanged[ids].sum(),second_age_ms=ages[1],max_age_ms=ages.max())

def combined(rows,f):
    return float(np.mean([float(v[f])**2 for v in rows])**.5) if rows else None

def audit(dest):
    checks=[];miss=[]
    for label in ('B','CD'):
        for key,stream,r,a,b in batches(label,{}):
            t,x=r['send_ns'],r['state']
            mt,m=r['raw_target_send_ns'],r['raw_target']
            i,j=t.searchsorted([a,b])
            first,_=forecast(t,x,i)
            ids=np.flatnonzero((mt>=a)&(mt<b)&np.r_[False,np.any(np.diff(m[:,LEG,0],axis=0)!=0,1)])
            check(mt[ids[0]]==a,'start')
            same=held(x[i-PREFIX:j])
            for guard in (0,500,1000,1450,1500,2000):
                checks.append(dict(clip=key,batch=stream,**trace(t[i-PREFIX:j],mt[ids],same,guard)))
            if key in ('B01','D1L'):
                left,right=(0,t.searchsorted(t[0]+3000*MS)) if key=='B01' else (i,j)
                flags=held(x[left:right])[:,LEG].all(1)
                for p in np.flatnonzero(flags):
                    res=(p+left-i-first)%256
                    if res>=3:
                        miss.append(dict(span='B_pre' if key=='B01' else key,index=int(p),board=t[left+p],phase=res))
    table(dest/'两拍.csv',checks);table(dest/'其他相位.csv',miss)
    changes=read(dest/'CD迁移.csv')
    summary=[]
    for batch in 'CD':
        for group in TAGS:
            for width in ('2','8','20','40'):
                for scope in ('clean','full'):
                    rows=[v for v in changes if v['batch']==batch and v['group']==group and v['window']==width
                          and v['selection']==scope and v['status']=='ok']
                    m={k:combined(rows,k) for k in ('zero','shift_only','unit_model','scale_only','joint_model','shift_1','shift_2','shift_4','shift_8')}
                    summary.append(dict(batch=batch,group=group,window=width,selection=scope,valid=len(rows),**m))
    table(dest/'迁移汇总.csv',summary)
if __name__=='__main__':
    import sys
    dest=Path(sys.argv[1])
    check(sha(dest/'冻结.json')==sys.argv[2],'parent')
    audit(dest)
