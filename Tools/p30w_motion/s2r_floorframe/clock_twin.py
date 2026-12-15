"""Same-wire arrivals on independent subscriptions of the same Ubuntu recorder."""
import numpy as np
import gzip,json,sys,hashlib,struct
from collections import defaultdict
from pathlib import Path
from .clock_math import MS

def overtaken(t,a,b):
    if (t.shape!=a.shape or t.shape!=b.shape or t.ndim!=1 or (np.diff(t)<=0).any() or
            (np.diff(a)<0).any() or (np.diff(b)<0).any()):raise ValueError('timing')
    seq=np.arange(len(t))
    latest=np.maximum(seq,b.searchsorted(a)-1)
    return latest-seq,t[latest]-t

def run(dest):
    from .clock_events import signed,read,require,table,write,LONG,g,light,sha
    from s2r_transfer.sessions import TOPICS
    pins={}
    def streams(paths,lo,hi):
        records=defaultdict(list)
        for p in paths:
            for line in gzip.decompress(signed(p,pins).read_bytes()).splitlines():
                _,h,topic,wire=json.loads(line)
                key=TOPICS[topic]
                if key=='cmd':continue
                data=bytes.fromhex(wire)
                t=struct.unpack_from('<q',data,17)[0]
                if lo<=t<hi:
                    records[key].append((t,h,hashlib.sha256(data).digest()))
        return records
    widths=[];hits=[]
    axes=read(dest/'轴窗.csv')
    tasks=[r for r in read(dest/'动作链.csv') if r['event'] in (*LONG,*g.FILES)]
    dmain=light.DIR/'raw'
    dpin=light.DIR/'定向遥测实录/raw'
    d0=min(int(r['on']) for r in tasks if r['event'] in LONG)-200*MS
    d1=max(int(r['off']) for r in tasks if r['event'] in LONG)+200*MS
    d={k:streams([p/f'{i:06d}.jsonl.gz' for i in v],d0,d1) for k,p,v in
                [('main',dmain,range(23,28)),('direct',dpin,range(59,75))]}
    for row in tasks:
        k=row['event']
        lo=int(row['on'])-200*MS;hi=int(row['off'])+200*MS
        if k in LONG:
            pair={s:{channel:[z for z in xx if lo<=z[0]<hi] for channel,xx in v.items()} for s,v in d.items()}
        else:
            path=(g.INPUT/(g.FILES[k]+'.json'))
            raw=[Path(v) for v in json.loads(signed(path,pins).read_text())['sha256'] if Path(v).parent==g.C/'raw']
            if k=='CR2':raw.append(g.C/'raw/000643.jsonl.gz')
            pair=dict(main=streams(sorted(raw),lo,hi),direct=streams([g.C/'自动补录'/g.FILES[k]/'data/raw.jsonl.gz'],lo,hi))
        axis_clocks={}
        for ch,limit in [('state',4),('target',4),('imu',10)]:
            left,right=[pair[p][ch] for p in ('main','direct')]
            require(len(left)==len(right) and all(i[::2]==j[::2] for i,j in zip(left,right)),'dual '+k+' '+ch)
            t=np.array([v[0] for v in left])
            require(t[0]-lo<=limit*MS and hi-t[-1]<=limit*MS and np.diff(t).max()<=limit*MS,'window '+k)
            hosts={p:np.array([v[1] for v in pair[p][ch]]) for p in pair}
            axis_clocks[ch]=dict(zip(t,zip(hosts['main'],hosts['direct'])))
            digest=hashlib.sha256(b''.join(z[2] for z in left)).hexdigest()
            for s,other in [('main','direct'),('direct','main')]:
                a,b=hosts[s],hosts[other]
                count,delta=overtaken(t,a,b)
                index=int(np.argmax(count))
                widths.append(dict(event=k,lane=ch,subscriber=s,wire_hash=digest,matched=len(t),behind=(a>b).sum(),
                    same=(a==b).sum(),p50=np.median(a-b)/MS,p95=np.percentile(a-b,95)/MS,
                    maximum=(a-b).max()/MS,overtaken=(count>0).sum(),max_packets=count[index],
                    max_age_ms=delta.max()/MS,at=t[index],before_ns=a[index],
                    later=t[index+count[index]],later_arrival=b[index+count[index]]))
        for ax in axes:
            if ax['event']!=k or ax['status']!='estimated':continue
            start=axis_clocks['target'][int(ax['mit_ns'])]
            a=axis_clocks['state'][int(ax['first_ns'])]
            b=axis_clocks['state'][int(ax['confirm_ns'])]
            times=(np.array(a)-start)/MS
            confirm=(np.array(b)-start)/MS
            require(abs(times[0 if k in LONG else 1]-float(ax['first_host_ms']))<1e-9,'host source')
            hits.append(dict(event=k,axis=ax['axis'],board_ms=ax['hi_ms'],main_ms=times[0],direct_ms=times[1],
                          main_confirm_ms=confirm[0],direct_confirm_ms=confirm[1],
                          cmd_skew_ms=(start[0]-start[1])/MS,feedback_skew_ms=(a[0]-a[1])/MS))
    table(dest/'双订阅.csv',widths)
    table(dest/'双订阅轴窗.csv',hits)
    write(dest/'双订阅来源.json',dict(inputs=pins,source=sha(Path(__file__))))
if __name__=='__main__':run(Path(sys.argv[1]))
