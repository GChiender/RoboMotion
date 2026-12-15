"""Read-only paired audit for quick.py outputs."""
import gzip,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from s2r_rgb.quick import f,digest,require,FIELDS,OLD,RECENT

ref,dest=map(Path,sys.argv[1:])
old=f.V/'predictions.jsonl.gz'
base=f.V.parent/'v9/raw.jsonl.gz'
scored=f.V/'scored.jsonl'
files={ref:RECENT,old:OLD,base:'8aba76c29c2167c7383d9ec757166103e9f48dee1391dfb1852c23746581cc0f',
       scored:'73242dfd1e3814cca57f88c8034a74a9b22e624818de78dcffda36c536cb30a6'}
require(all(digest(x)==s for x,s in files.items()),'input hash')
def rows(path):
    with (gzip.open(path) if path.suffix=='.gz' else path.open()) as fp:return list(map(json.loads,fp))
def key(r):return tuple(r[k] for k in FIELDS)
def metric(q):
    return dict(alarm=q['alarm'],obstacle='obstacle' in q['alarm_reasons'],people=bool(q['people']),
        near=bool(q['near']),uncertain=bool(q['uncertain']),near_alarm='near_person' in q['alarm_reasons'],
        uncertain_alarm='uncertain_person' in q['alarm_reasons'])
def compare(items):
    counts={}
    for q,v in items:
        for k,b in metric(q).items():
            c=counts.setdefault(k,Counter(dict(both=0,v10_only=0,quick_only=0,neither=0)))
            c[['neither','quick_only','v10_only','both'][2*int(metric(v)[k])+int(b)]]+=1
    return counts
def timing(values):
    return dict(zip(['p50','p95','p99','max'],np.round(np.percentile(values,[50,95,99,100]),4)))
def summarize(q,v):
    items=list(zip(q,v,strict=True))
    batches={}
    for a,b in items:
        require(a['v10_alarm']==b['alarm'] and a['combined_alarm']==(a['alarm'] or b['alarm']),'union')
        batches.setdefault(a['batch'],[]).append(a)
    pairs=[g for g in batches.values() if len(g)==2]
    for g in batches.values():
        require(all(e['size']==len(g) and e['pair_ms']==g[0]['pair_ms'] and e['decode_ms']==g[0]['decode_ms'] for e in g),'timing')
    return dict(frames=len(q),by_frame=compare(items),pairs=len(pairs),singletons=len(batches)-len(pairs),
       dual_pair_alarm={k:sum(any(r[k] for r in g) for g in pairs) for k in ('alarm','v10_alarm','combined_alarm')},
       inference_ms=timing([g[0]['pair_ms'] for g in pairs]),total_ms=timing([g[0]['pair_ms']+g[0]['decode_ms'] for g in pairs]))
out=dict(inputs={p.name:s for p,s in files.items()})
for tag,source in [('fresh',ref),('old',old)]:
    q=rows(dest/(tag+'.jsonl'))
    original=rows(source)
    require(list(map(key,q))==list(map(key,original)),'source')
    v=[f.anonymous(x['V10']) for x in original] if tag=='old' else original
    out[tag]=summarize(q,v)
    print(tag,out[tag])
raw=rows(base)
require(list(map(key,q))==list(map(key,raw)),'base order')
out['base_disagreements']=sum(any(a[k]!=val for k,val in f.anonymous(b['base']).items()) for a,b in zip(q,raw,strict=True))
labels={(r['camera'],r['segment'],r['idx'],r['sha256']):bool(r['gt']) for r in rows(scored)}
items=[(a,b,labels[key(a)[:-1]]) for a,b in zip(q,v,strict=True) if key(a)[:-1] in labels]
require(len(items)==len(labels)==96,'labels')
out['labeled']={str(positive):compare([(a,b) for a,b,y in items if y==positive]) for positive in [True,False]}
print('base disagreements',out['base_disagreements'],'labels',out['labeled'])
with (dest/'metrics.json').open('x') as fp:json.dump(out,fp,indent=2)
