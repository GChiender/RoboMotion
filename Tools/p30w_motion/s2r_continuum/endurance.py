"""Reconstruct a new continuous timing run. Never reuse a measured latency after the source ends."""
from pathlib import Path
import json,sys
from functools import lru_cache
from .core import HERE,require,read,save,sha
from .long_source import stream,model_inputs
from .proof import inputs,metric,FLAGS,check,phase
from .runclock_external import FIELDS as CLOCK
from .runclock import partition
from s2r_isolation.score import FIELDS,MS,timeline,verify,pct
from s2r_headstart.integrity import valid

def comparison(row,baseline):
    if baseline is None:return None,None,None
    return tuple(sum(row[k]!=baseline[k] for k in keys) for keys in (FIELDS,FLAGS,['crops']))

def portion(name,ticks):
    def values(k):return [x[k] for x in ticks if x[k] is not None]
    def count(k):return sum(values(k)) if values(k) else None
    alarm=values('alarm')
    late=[x for x in ticks if x['late']]
    return dict(name=name,pairs=len(ticks),compared=len(values('changes')),start=ticks[0]['seq'],end=ticks[-1]['seq'],
        late=len(late),first_ms=late[0]['deadline_ns']//MS if late else None,
        slack=min(values('slack_ns')),sensitive=sum(v>0 for v in values('phases_late')),phase_total=count('phases_late'),
        changes=count('changes'),flags=count('flags'),diff_crop=count('diff_crop'),crops=count('crops'),
        early_crop=count('early_crop'),alerts=len(alarm),alarm95=pct(alarm,95) if alarm else None,
        median=pct(values('latency_ns'),50),p95=pct(values('latency_ns'),95),maximum=max(values('latency_ns')))

def compute(src):
    ref=HERE/'实测'
    inputs(ref)
    old,meta=[json.loads((p/'环境.json').read_text()) for p in (ref,src)]
    for k in ['manifest','source','physical']:require(old[k]==meta[k],k)
    for a,b in zip(old['models'],meta['models'],strict=True):
        require(all(a[k]==b[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')) and
                all(a[k][f]==b[k][f] for k in ('main','aux') for f in ('before','after','fused')),'model')
    require(meta['base']==sha(ref/'整场.csv') and meta['plan']==sha(HERE/'extended.md') and
            meta['input_sha']==sha(src/'输入.csv'),'plan')
    require(meta['code']=={k:sha(Path(__file__).with_name(k+'.py')) for k in
            ('long_engine','core','pipeline','long_measure','long_source')},'implementation')
    frames,dues,sides,ids=stream()
    require(model_inputs(src/'输入.csv')==(dues,sides,ids),'capture')
    raw=read(src/'整场.csv')
    verify(raw,'overlap',0,ids,dues)
    prev=None
    for x,pair in zip(raw,sides,strict=True):
        require(int(x['early'])==1 and valid(x,pair,prev) and check(x,1,'8,10,12,14'),'pipeline timing')
        prev=int(x['feature_ns'])
    baseline=read(ref/'整场.csv')
    require(len(baseline)==8082 and len(raw)==13464 and all(comparison(raw[i],baseline[i])==(0,0,0)
            for i in range(8)),'preheat')
    ticks=timeline(frames,[int(x['due_latency_ns']) for x in raw[8:]])
    for i,(t,r) in enumerate(zip(ticks,raw[8:],strict=True)):
        prior=baseline[i+8] if i<8074 else None
        if prior:require(all(r[k]==prior[k] for k in ('seq','due_ns','rear_due_ns','front_due_ns')),'wrong pair')
        changes,flags,crop=comparison(r,prior)
        t.update(**metric(r),measure_seq=ids[i+8],transfer_seq=frames[i][7],changes=changes,flags=flags,
            crops=int(r['crops']),diff_crop=crop,phases_late=len(phase(t['previous_ns'],t['commit_ns'])))
        require(t['adjustment']+t['launch']+t['device']+t['tail']==t['latency_ns'],'time accounting')
    return ticks

def bind(rows,expected):
    if rows!=expected:raise ValueError('clock not tied to the measured timing')
    partition(rows,0)
    return rows

@lru_cache(None)
def reference(digest):
    return [tuple(row[k] for k in CLOCK) for row in compute(HERE/'长测')]

def parse(path):
    key=sha(path)
    observed=[tuple(int(r[k]) for k in CLOCK) for r in read(path)]
    require(key==sha(path),'source changed')
    return bind(observed,reference(sha(HERE/'长测/整场.csv')))

def export(src,dest):
    ticks=compute(src)
    report=[portion('all',ticks),portion('overlap',ticks[:8074]),portion('new',ticks[8074:])]
    dest.mkdir()
    save(dest/'逐对.csv',ticks)
    save(dest/'汇总.csv',report)
    print(*report,sep='\n')
if __name__=='__main__':export(*map(Path,sys.argv[1:]))
