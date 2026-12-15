"""Verify bounded gyro prefixes, event binding and aggregate detections."""
from pathlib import Path
import json,sys
from collections import defaultdict
import numpy as np
from .texture_run import read,write,dump,digest,need,configuration,source_inputs,core,BATCH
from .texture_idle import limit

def grouped(rows,fields):
    index=defaultdict(list)
    for r in rows:index[tuple(r[k] for k in fields)].append(r)
    for key,values in sorted(index.items()):yield dict(zip(fields,key)),values

def main(q):
    need(configuration()==json.loads((q/'冻结.json').read_text()),'design')
    need(limit(q)==json.loads((q/'静态冻结.json').read_text()),'shadow')
    t,h,g,_,_=source_inputs()
    orig=[];runs=[];prefix=0
    for name in BATCH:
        d=q/name
        frames=read(d/'原片基线.csv')
        flags=read(d/'静态标记.csv')
        steps=read(d/'注入过程.csv')
        events=read(d/'事件.csv')
        lookup={}
        for x,y in zip(frames,flags,strict=True):
            c,i=x['camera'],int(x['seq'])
            need((x['camera'],x['seq'])==(y['camera'],y['seq']),'flag')
            x['shadow']=int(y['alarm'])
            lookup[c,i]=x
            j=int(x['imu_idx'])+1
            need(int(t[j-1])<=int(x['board']) and int(h[j-1])<=int(x['host']),'future')
            if (c,i-1) in lookup:
                v=core.rate(t[:j],g[:j],h[:j],int(lookup[c,i-1]['board']),int(x['board']),int(x['host']))
                need(v==(float(x['degrees']) if x['degrees'] else None),'prefix')
                prefix+=1
        orig.extend(frames)
        need(len(steps)==len(events)*5,'length')
        for i,(e,b) in enumerate(zip(events,read(d/'静态补充.csv'),strict=True)):
            block=steps[5*i:5*i+5]
            names=['first','camera','panel','mode']
            need(all(e[k]==s[k] for s in block+[b] for k in names),'binding')
            c=e['camera'];a=int(e['anchor'])
            seq=[int(r['seq']) for r in block]
            need(seq==list(range(a+1,a+6)),'window')
            digests=[lookup[c,a]['raw']]+[s['injected'] for s in block]
            sha=next((str(j) for j in range(5) if digests[j]==digests[j+1]),'')
            alarm=next((s['seq'] for s in block if s['cause']!='none'),'')
            need((sha,alarm,int(bool(alarm)))==(e['hash_tick'],e['alarm'],int(e['hit'])),'alarm')
            if alarm:
                end=int(lookup[c,int(alarm)]['host'])
                need(float(e['lag_ms'])==(end-int(lookup[c,a+1]['host']))/core.MS and
                     float(e['last_valid_age_ms'])==(end-int(lookup[c,a]['stamp']))/core.MS,'latency')
            e['shadow']=int(b['candidate'])
            runs.append(e)
    raw=[]
    for k,s in grouped(orig,['batch','camera','band','status']):
        raw.append(dict(**k,count=len(s),alarm=sum(x['cause']!='none' for x in s),shadow=sum(x['shadow'] for x in s)))
    write(q/'原始汇总.csv',raw)
    stats=[]
    for k,s in grouped(runs,['batch','panel','group','mode']):
        lag=[float(x['lag_ms']) for x in s if x['alarm']]
        pct=lambda p:round(float(np.percentile(lag,p)),3) if lag else None
        stats.append(dict(**k,n=len(s),hit=len(lag),miss=len(s)-len(lag),
            immediate=sum(x['first']==x['alarm'] for x in s),hash_only=sum(bool(x['hash_tick']) for x in s),
            within250=sum(float(x['last_valid_age_ms'])<=250 for x in s if x['alarm']),
            host_p50=pct(50),host_p95=pct(95),host_max=pct(100),
            covered=sum(int(x['covered']) for x in s),shadow=sum(x['shadow'] for x in s)))
    write(q/'按事件.csv',stats)
    write(q/'按首帧.csv',[dict(**k,n=len(s),immediate=sum(x['first']==x['alarm'] for x in s))
          for k,s in grouped(runs,['batch','panel','initial','mode'])])
    dump(q/'前缀复核.json',dict(source=digest(Path(__file__)),prefix=prefix,observations=len(orig),events=len(runs)))
if __name__=='__main__':main(Path(sys.argv[1]))
