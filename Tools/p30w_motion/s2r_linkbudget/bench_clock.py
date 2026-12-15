"""Apply actual measured V10 service to the new transfer assumption, including serial queuing."""
import sys
from pathlib import Path
from .trace import original,MS,capacity,stages,expiry,coverage,CALL,TTL,save,require
from .trial import HERE
from s2r_gapstudy.review import read

def evaluate(label,arm,rows,p,work_rate=100):
    previous=-10**12
    waits=[]
    limits=[]
    shots=[]
    frames=0
    for r in rows:
        seq=int(r['seq'])
        k=seq-7
        after,rtime=map(int,p[k,1:3])
        start=int(p[k-1,1]-p[k-1,5])
        ns=int(r['service_ns'])
        work=(ns*work_rate+99)//100
        _,begin,last=stages(rtime+45*MS,20*MS,work,previous)
        previous=last
        if int(r['warm']):continue
        frames+=1
        if frames==1:continue
        limits.append((last,start+TTL))
        waits.append(begin-rtime-65*MS)
        shots.append(capacity(start,last,0))
    require(len(shots)==575,'cadence')
    intervals=coverage(limits)
    return dict(experiment=label,arm=arm,residence_pct=work_rate,transitions=len(shots),
        window_ok=sum(t<=expiry(d-TTL) for t,d in limits),all_phases=sum(s>=0 for s in shots),
        worst_ns=min(shots),minimum_bad=min(n for a,b,n in intervals),queue_max=max(waits),
        clean_ns=sum(b-a for a,b,n in intervals if n==0))
def main(dest):
    p,_=original()
    out=[]
    for k in ('run','hold'):
        data=read(HERE.parent/'speed/正式'/k/'逐对.csv')
        for arm in ('splitA1','splitB1','splitB2','splitA2'):
            rows=[r for r in data if r['arm']==arm]
            require([int(v['seq']) for v in rows]==list(range(4465,5049)),'sample timing')
            lo=0;hi=100
            while lo<hi:
                pct=(lo+hi+1)//2
                if evaluate(k,arm,rows,p,pct)['worst_ns']>=0:lo=pct
                else:hi=pct-1
            row=evaluate(k,arm,rows,p)
            row['max_pct']=lo
            row['at50ms']=sum(int(x['service_ns'])<=50*MS for x in rows[8:])
            row['n']=len(rows)-8
            out.append(row)
            print(k,arm,row['window_ok'],row['minimum_bad'],lo,row['at50ms'])
    dest.mkdir()
    save(dest,'计时',out)
if __name__=='__main__':main(Path(sys.argv[1]))
