"""Review true CPU timing with separate first-only and paired completion clocks."""
from pathlib import Path
import numpy as np
import json
import sys
from .transport_bench import read,save,inputs,require,ARMS,sha
from .transport_floor import projected,correction,ORDER

def validate(r,arm,rx,both):
    require(r['arm']==arm and r['rx']==rx and r['due']==(rx if arm=='C' else both),'release')
    require(rx<=r['due']<=r['submit']<=r['begin']<=r['decoded']<=r['prepared']
            <=r['joined']<=r['ready'] and both<=r['joined'],'chronology')
    require(len(r['pixels'])==64,'summary')
    return True

def paired(rows,arms,cases,seen):
    index=0
    results=[]
    for run,arm in enumerate(arms):
        for name,group in cases.items():
            previous=-1
            for i,(k,n,tm) in enumerate(group):
                both=max(tm)
                part=[]
                for j in range(2):
                    row=rows[index]
                    index+=1
                    x={key:v if key in ('arm','clip','pixels') else int(v) for key,v in row.items()}
                    require((x['run'],x['clip'],x['index'],x['source'],x['image'],x['side'])==
                            (run,name,i,k,n,j),'identity')
                    validate(x,arm,tm[j],both)
                    require(seen.setdefault((n,j),x['pixels'])==x['pixels'],'pixel disagreement')
                    part.append(x)
                early=int(tm[1]<tm[0])
                a,b=part[early],part[1-early]
                require(a['ready']==b['ready']>previous and a['joined']==b['joined'],'order')
                prev=previous
                previous=a['ready']
                results.append(dict(run=run,arm=arm,kind=name[0],clip=name,index=i,source=k,image=n,
                    first='video2' if early else 'video0',lead=both-min(tm),rx=both,terminal=a['ready'],
                    service=a['ready']-both,previous_overlap=max(0,prev-min(tm)),
                    earlier_done=both-a['prepared'] if arm=='C' else None,
                    early_decode=both-a['decoded'],first_submit=a['submit']-a['due'],late_submit=b['submit']-b['due'],
                    first_queue=a['begin']-a['submit'],late_queue=b['begin']-b['submit'],
                    first_decode=a['decoded']-a['begin'],late_decode=b['decoded']-b['begin'],
                    first_work=a['prepared']-a['decoded'],late_work=b['prepared']-b['decoded'],
                    coordinator=a['ready']-max(a['prepared'],b['prepared']),behind=max(0,a['prepared']-b['prepared'])))
    require(index==len(rows),'trailing records')
    return results

def stats(values):
    ms=np.array(values,dtype='f8')/1e6
    q=np.percentile(ms,[0,5,50,95,99,100])
    return dict(n=len(ms),positive=int((ms>0).sum()),negative=int((ms<0).sum()),mean=ms.mean(),
                **dict(zip(('min','p05','median','p95','p99','max'),q)))

def report(rows,folder):
    summary=[]
    comparisons=[]
    for kind in 'DHU':
        subset=[r for r in rows if r['kind']==kind]
        arms=ARMS if kind!='U' else ORDER
        ref=sorted(set(arms))
        for arm in ref:
            sub=[r for r in subset if r['arm']==arm]
            for label in ('service','lead','first_queue','late_queue','first_decode','late_decode','earlier_done',
                          'early_decode','coordinator','previous_overlap','behind','late_submit'):
                values=[r[label] for r in sub if r[label] is not None]
                if values:summary.append(dict(kind=kind,arm=arm,metric=label,**stats(values)))
        outcomes={}
        for r in subset:outcomes.setdefault((r['clip'],r['source']),{})[r['run']]=r
        for rank in (0,1):
            for (clip,k),runs in outcomes.items():
                trials={a:runs[[i for i,z in enumerate(arms) if z==a][rank]] for a in ref}
                b,c=trials['B'],trials['C']
                require(b['lead']==c['lead'] and b['rx']==c['rx'],'input clocks')
                comparisons.append(dict(kind=kind,rank=rank,clip=clip,source=k,image=c['image'],
                    lead=c['lead'],first=c['first'],C=c['service'],B=b['service'],B_minus_C=b['service']-c['service'],
                    A=trials['A']['service'] if 'A' in ref else None,
                    A_minus_B=trials['A']['service']-b['service'] if 'A' in ref else None,
                    A_minus_C=trials['A']['service']-c['service'] if 'A' in ref else None))
        for metric in ('B_minus_C','A_minus_B','A_minus_C'):
            for tag in ('both','0','1'):
                v=[x[metric] for x in comparisons if x['kind']==kind and x[metric] is not None and
                   (tag=='both' or int(tag)==x['rank'])]
                if v:summary.append(dict(kind=kind,arm=tag,metric=metric,**stats(v)))
    save(folder/'工作站逐对.csv',rows)
    save(folder/'同图比较.csv',comparisons)
    save(folder/'耗时ms.csv',summary)

def run(source,out):
    cases,d,h,info,old=inputs()
    runs=correction(cases,projected(d,h))
    settings=json.loads((source/'条件.json').read_text())
    require(all(sha(Path(__file__).with_name(s))==digest for s,digest in settings['bench'].items()),'measurement code')
    seen={}
    rows=paired(read(source/'事件.csv'),ARMS,cases,seen)
    rows+=paired(read(source/'边界事件.csv'),ORDER,runs,seen)
    require(len(rows)==6336,'measurements')
    report(rows,out)
    meta=dict(views=len(seen),records=len(rows),counts={n:len(v) for n,v in {**cases,**runs}.items()},
              clips={p.name:sha(p) for p in sorted(source.iterdir()) if p.is_file()})
    (out/'测量复核.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
