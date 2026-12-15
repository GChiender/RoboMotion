"""Aggregate original-stream and paired-control evidence; no row selection on detection."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np

from . import still_prefix as verify
from .still_cases import src,FLAGS
from .still_novelty import extend,MODES,NEW


def sets(rows,*keys):
    parts=defaultdict(list)
    for r in rows:
        parts[tuple(r[k] for k in keys)].append(r)
    for k,part in sorted(parts.items()):
        yield dict(zip(keys,k)),part


def pct(vals,q):
    return round(float(np.percentile(vals,q)),6) if vals else None


def main(out):
    src.need(extend(out)==json.loads((out/'新增登记.json').read_text()),'provenance')
    bycamera=[]
    totals=[]
    events=[]
    orig=[]
    timebase=[]
    samples=src.read(out/'本地计算耗时.csv')
    for ch,part in sets(samples,'camera'):
        for field in ('elapsed_ms','with_candidates_ms'):
            vals=[float(r[field]) for r in part]
            timebase.append(dict(**ch,scope=field,n=len(vals),p50=pct(vals,50),p95=pct(vals,95),
                                 p99=pct(vals,99),maximum=pct(vals,100)))
    src.write(out/'计算耗时汇总.csv',timebase)
    prefix=src.read(out/'前缀复核.csv')
    observed=src.read(out/'新增复算.csv')
    src.need(len(observed)==len(prefix)==19800 and len(samples)==994,'coverage')
    src.need(all(r['matched']=='1' for r in prefix+samples),'reconstruction')
    for batch in ('D1','D2'):
        raw=src.read(out/(batch+'原片新增.csv'))
        for group,rows in sets(raw,'camera','band','support'):
            for method in ('check','joined','region'):
                orig.append(dict(batch=batch,**group,detector=method,n=len(rows),
                                 alert=sum(r[method] in FLAGS for r in rows),
                                 unknown=sum(r[method] not in FLAGS+('none',) for r in rows)))
    src.write(out/'原片统计.csv',orig)
    for key,block in sets(observed,'camera','group','method','first'):
        fresh=[r for r in block if r['kind']=='fresh']
        frozen=[r for r in block if r['kind']=='frozen']
        src.need(len(fresh)==len(frozen)==5,'length')
        for i,(x,y) in enumerate(zip(fresh,frozen)):
            src.need(all(x[k]==y[k] for k in ('seq','board','host','stamp','seed','quality','band','support')),'control')
            src.need(int(x['seq'])==int(x['first'])+i,'timeline')
            if i:
                src.need(x['prev_digest']==fresh[i-1]['digest'] and y['prev_digest']==frozen[i-1]['digest'],'prior')
            else:
                src.need(x['prev_digest']==y['prev_digest'],'anchor')
        for detector in ('check','joined','region'):
            hit=next((r for r in frozen if r[detector] in FLAGS),None)
            fp=next((r for r in fresh if r[detector] in FLAGS),None)
            events.append(dict(**key,detector=detector,hit=int(hit is not None),false=int(fp is not None),
                            first_bad=hit['seq'] if hit else None,first_false=fp['seq'] if fp else None,
                            lag=float(hit['from_first_ms']) if hit else None,
                            age=float(hit['last_good_age_ms']) if hit else None,
                            unknown_frozen=sum(r[detector] not in FLAGS+('none',) for r in frozen),
                            unknown_fresh=sum(r[detector] not in FLAGS+('none',) for r in fresh)))
    src.need(len(events)==198*len(MODES+NEW)*3,'event coverage')
    src.write(out/'成对事件.csv',events)
    for grouping,target in [(('detector','group','method'),totals),(('detector','group','method','camera'),bycamera)]:
        for key,rows in sets(events,*grouping):
            lag=[r['lag'] for r in rows if r['hit']]
            target.append(dict(**key,n=len(rows),hits=len(lag),miss=len(rows)-len(lag),false=sum(r['false'] for r in rows),
                           clean_hit=sum(r['hit'] and not r['false'] for r in rows),
                           immediate=lag.count(0),in250=sum(r['hit'] and r['age']<=250 for r in rows),
                           p50=pct(lag,50),p95=pct(lag,95),maximum=pct(lag,100),
                           unknown_frozen=sum(r['unknown_frozen'] for r in rows),
                           unknown_fresh=sum(r['unknown_fresh'] for r in rows)))
    src.write(out/'事件汇总.csv',totals)
    src.write(out/'逐侧事件.csv',bycamera)
    src.dump(out/'复核结果.json',dict(frames=len(prefix),native=len(samples),pairs=len(events)//3,
             code={p.name:src.digest(p) for p in [Path(__file__),Path(verify.__file__)]}))


if __name__=='__main__':
    main(Path(sys.argv[1]))
