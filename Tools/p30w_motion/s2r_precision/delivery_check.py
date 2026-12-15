"""Replay maximal clean candidate local windows through the unchanged 20 ms timing gate."""
from pathlib import Path
import sys
from s2r_async.clock_tools import need,read,write,digest,dump
from s2r_async.lease import Fresh,STEP,MS
from s2r_async.schedule import original
from .delivery import CAP
import numpy as np

def inspect(vision,out):
    data=original(vision/'本台图像时序01')
    pairs=read(out/'逐对.csv')
    side=read(out/'逐侧.csv')
    events=read(out/'全段事件.csv')
    check=[]
    for method in ('parent','first'):
        for mode in ('each30_80','join_80'):
            base=[x for x in pairs if x['method']==method and x['mode']==mode]
            summary=next(r for r in read(out/'分组.csv') if r['method']==method and r['mode']==mode and r['kind']=='quiet')
            a,b=int(summary['longest_a']),int(summary['longest_b'])
            rows=[(int(x['seq']),int(x['stamp_ns']),int(x['ready_ns']),int(x['age_margin_ns']),(0,0),x['link']=='1')
                  for x in base[a:b+1]]
            need(all(not any([v['early'],v['alarm'],v['people_risk']]) for v in data[a:b+1]),'alerts')
            need(all(not rows[0][1]-rows[0][3]<=int(f['at_ns'])<=rows[-1][2]+2*STEP
                 for f in events if f['method']==method),'telemetry')
            for offset in range(20):
                test=Fresh();i=0
                start=rows[0][2]+offset*MS
                first=None
                for now in range(start,rows[-1][2]+STEP,STEP):
                    batch=[]
                    while i<len(rows) and rows[i][2]<=now:
                        batch.append(rows[i]);i+=1
                    value=test.tick(now,batch)
                    need(not value['fault'] and (i>=3)==value['valid'],'validity')
                    if i==3 and first is None:first=now
                need(i==len(rows),'all samples')
                check.append(dict(method=method,mode=mode,offset=offset,a=a,b=b,count=i,
                                  from_third_ms=(now-first)//MS))
    bound=[]
    for d in (-10,-5,-2,-1,0,1,2,5,10,20):
        z=np.load(out/'arrivals.npz'); caps={}
        for k in CAP:
            a=z['parent_'+k];b=z['direct_'+k]
            ti,ia,ib=np.intersect1d(a[:,0],b[:,0],assume_unique=True,return_indices=True)
            need(np.all(np.diff(ia)==1) and np.all(np.diff(ib)==1),'record continuity')
            host=np.minimum(a[ia,1]+max(0,-d)*MS,b[ib,1]+max(0,d)*MS)
            need(np.all(np.diff(host)>0),'order')
            caps[k]=int(np.sum(np.diff(host)>20*MS))
        bound.append(dict(direct_minus_parent_ms=d,**caps,total=sum(caps.values())))
    write(out/'单窗复演.csv',check)
    write(out/'合流敏感性.csv',bound)
    dump(out/'校核.json',dict(trace_windows=len(check),sensitivity=bound,
        source={x.name:digest(x) for x in Path(__file__).parent.glob('delivery*.py')}))
    print('rechecked',len(check),'gate windows',bound)
if __name__=='__main__': inspect(*map(Path,sys.argv[1:]))
