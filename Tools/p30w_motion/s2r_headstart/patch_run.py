"""Offline front+rear protection replay, with injected changes to rear content only."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from s2r_interleave.repeat_sim import write,check,digest
from s2r_split.rear_guard import summarize
from .patch_source import HERE,checks,load,map_rows
from .patch_case import entries,diagnose,with_baseline,balanced,KINDS,NEGATIVE,ORDER
from .patch import classes

def lock():
    body=checks()
    body.append(dict(file=Path(__file__).name,sha256=digest(Path(__file__))))
    maps=[dict(split=g,site=r['site'],layout=r['shape_sha256']) for g,r in map_rows()]
    return dict(inputs=body,maps=maps)

def freeze():
    doc=dict(time=datetime.now(timezone.utc).isoformat(),locked=lock())
    with (HERE/'冻结.json').open('x') as f:
        json.dump(doc,f,ensure_ascii=False,indent=2)
        f.write('\n')

def first_alarm(frame,records,original,index,full=False):
    # Each clean run is verified over the entire trace. With no earlier latch, all
    # original suffixes use at most 11 packets. Retain both cameras in the replay.
    if index and records[index-1,11]:
        return 0
    a=0 if full else max(0,index-11)
    changed=[(original[index+j][0],sha256(im).digest()) for j,im in enumerate(frame)]
    state=summarize(records[a:index+8],original[a:index]+changed)[-8:]
    return next((i for i,row in enumerate(state) if row[5]),None)

def data_row(group,site,r,source,kind,x,blobs,q,reference,base,other=None):
    timing=r[:,0]
    fields=with_baseline(base,diagnose(x,r,blobs))
    for k in ['plus_rgb','plus_packet','plus_moving','plus_all']:
        check(base is None or fields[k]<=base,'lost rejection')
    quality=ORDER if kind.startswith('ordered') else q
    altered=int(np.any(x!=reference,axis=(1,2,3)).sum())
    row=dict(split=group,site=site,section=classes(r),serial=int(r[0,1]),last=int(r[-1,1]),
           first_ms=float(timing[0]),last_ms=float(timing[-1]),kind=kind,
           positive=int(kind not in NEGATIVE),effective=altered,
           packet_available=int(bool(blobs)),quality='-'.join(str(v) for v in quality) if blobs else '',
           clean_sha256=source,**fields)
    for k in ['original','plus_rgb','plus_packet','plus_moving','plus_all','packet','rgb']:
        when=fields[k]
        row[k+'_ms']=float(timing[when]-timing[0]) if when is not None else None
    return row

def measure(group,meta,source_pins):
    site=meta['site']
    r,frames,hashes,pairs,pins=load(group,meta)
    source_pins.extend(pins)
    start=int(np.flatnonzero(r[:,10])[0])
    index=range(start,len(r)-7,8)
    labels={j:classes(r[j:j+8]) for j in index}
    selected=balanced(labels)
    if group=='old':
        selected=[int(np.where(r[:,1]==k)[0][0]) for k in (125,244)]
        index=selected
    original=[];trials=[]
    for j in index:
        w=r[j:j+8]
        x=frames[j:j+8]
        source=sha256(np.ascontiguousarray(x)).hexdigest()
        baseline=next((i for i,k in enumerate(w) if k[11]),None)
        base=data_row(group,site,w,source,'clean',x,[],[],x,baseline)
        base['picked']=int(j in selected)
        original.append(base)
        if j not in selected:continue
        group_index=0 if group=='old' else 1
        q=np.random.default_rng([6301,group_index,int(site[1:]),int(w[0,1])]).choice(
            np.arange(32,97),8,replace=False)
        versions={k:entries(x,k,q) for k in KINDS}
        for kind,(images,blobs) in versions.items():
            ref={'ordered':'ordered_live','random':'random_live','combined':'random_live'}.get(kind,kind)
            expected=versions[ref][0] if blobs else x
            base_alarm=first_alarm(images,r,hashes,j)
            if kind=='clean':check(baseline==base_alarm,'original alarm')
            if group=='old' or (j==selected[0] and kind=='held'):
                check(base_alarm==first_alarm(images,r,hashes,j,True),'full prefix')
            trials.append(data_row(group,site,w,source,kind,images,blobs,q,expected,base_alarm))
    count=Counter(x['section'] for x in original)
    coverage=dict(split=group,site=site,layout=meta['shape_sha256'],received=len(r),armed_at=start,
             after_last=(len(r)-start)%8 if group!='old' else None,windows=len(original),
             still=count['still'],moving=count['moving'],mixed=count['mixed'],gap=count['gap'],
             selected=len(selected),prior_locked_rows=int(np.sum(r[:,11]>0)),source_scale=meta.get('scale','1'))
    return original,trials,coverage

def run(folder):
    check(json.loads((HERE/'冻结.json').read_text())['locked']==lock(),'frozen plan or code')
    originals=[];trials=[];coverage=[];inputs=checks()
    for group,meta in map_rows():
        a,b,c=measure(group,meta,inputs)
        originals.extend(a);trials.extend(b);coverage.append(c)
        print(group,meta['site'],len(a),len(b),flush=True)
    for name,items in [('自然',originals),('注入',trials),('覆盖',coverage),('输入',inputs)]:
        write(folder/(name+'.csv'),items)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(Path(sys.argv[1]))
