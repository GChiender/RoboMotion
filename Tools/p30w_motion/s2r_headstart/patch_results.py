"""Group the frozen rows first by corpus, then by motion, challenge, and route."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys
from .patch_case import NEGATIVE
from s2r_interleave.repeat_sim import check,rows,write

def group(data,series,splitter):
    pools=defaultdict(list)
    for r in data:
        split,section=splitter(r)
        pools[series,split,section,r['kind']].append(r)
    yield from sorted(pools.items())

def score_case(keys,items,fields,sig,primary=False):
    series,split,part,kind=keys
    clean=kind in NEGATIVE
    meta=dict(series=series,split=split,section=part,kind=kind,n=len(items),
              distinct=len(set(sig(r) for r in items)),positive=int(not clean))
    totals={};ledger=[];exceptions=[]
    def flag(x,k):
        return x[k]!='' if primary else bool(int(x[k]))
    for key in fields:
        hits=sum(flag(x,key) for x in items)
        totals[key]=hits
        dkey=key+'_ms'
        elapsed=[float(x[dkey]) for x in items if x.get(dkey,'')!='']
        available=key not in ['packet','whole','first_packet','zone','packet_flag','region_flag'] or (
            kind not in ('clean','upper','center','held') or (series=='D' and kind in ('clean','held')))
        if not available:continue
        ledger.append(dict(**meta,method=key,hit=hits,rate=hits/len(items),fp=hits if clean else None,
                      fn=None if clean else len(items)-hits,
                      p50_ms=float(np.median(elapsed)) if elapsed else None,
                      p95_ms=float(np.percentile(elapsed,95)) if elapsed else None))
        issue=next((x for x in items if flag(x,key)==clean),None)
        if issue:
            exceptions.append(dict(series=series,split=split,section=part,kind=kind,method=key,
                                   error='fp' if clean else 'fn',site=issue.get('site','D'),
                                   serial=issue['serial'],quality=issue.get('quality','')))
    return dict(**meta,**totals),ledger,exceptions

def run(folder):
    v_fields=['original','local','recode','packet','rgb','rgb_moving','packet_moving','plus_rgb','plus_packet','plus_moving','plus_all']
    z_fields=['first_rgb','first_packet','local','whole','zone','cue','flag','local_flag','packet_flag','region_flag']
    d_fields=['first_rgb','first_packet','local','whole','zone','cue']
    values=[];examples=[]
    for family,fields,sources,splitter,sig in [
        ('V',v_fields,[('自然','V_all'),('注入','V_sample')],lambda r:(r['split'],r['section']),lambda r:r['clean_sha256']),
        ('Z',z_fields,[('追加自然','Z_all'),('追加对照','Z_sample')],
             lambda r:('Z' if r['site'].startswith('Z') else 'old',r['section']),lambda r:r['sha256']),
        ('D',d_fields,[('实拍','D')],lambda r:('D','still' if r['part']=='still' else 'turn'),lambda r:r['serial'])]:
        summary=[]
        for name,tag in sources:
            data=rows(folder/(name+'.csv'))
            for keys,items in group(data,tag,splitter):
                out,stats,bad=score_case(keys,items,fields,sig,family=='V')
                summary.append(out);values.extend(stats);examples.extend(bad)
        write(folder/(family+'汇总.csv'),summary)
    write(folder/'误漏.csv',values)
    write(folder/'反例索引.csv',examples)
    print('grouped',len(values),len(examples))

if __name__=='__main__':run(Path(sys.argv[1]))
