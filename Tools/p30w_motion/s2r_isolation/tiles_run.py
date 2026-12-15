"""Read archived imagery, no output images and no action API."""
import cv2,numpy as np
from pathlib import Path
import sys
from s2r_interleave.repeat import first_cycle
from s2r_interleave.repeat_real import key,resize
from s2r_interleave.repeat_sim import digest,rows,write,check
from .tiles import cells,detect
from .tiles_windows import region,event
from .tiles_source import (setup,INPUTS,PRIOR,sources,image,MODES,timings,triplets)

CORE=('original','different','partial')
EXTRA=('nonmonotonic','bottom','center','combined','live_recode')
BASE_Q=(70,76,80,85,90,95)
ALT_Q=(33,91,42,85,57,66)
THRESHOLD='9e7c3d025eb694edc8af06c28b74629abcb76160c4542ae3a77dd4d2df9c8a79'

def variant(data,kind):
    first=data[0]
    for j,live in enumerate(data):
        if kind=='original':
            yield live
        elif kind in ('partial','bottom','center'):
            yield region(first,live,kind)
        else:
            if kind in ('different','nonmonotonic'):out=first
            elif kind=='combined':out=region(first,live,'partial')
            elif kind=='live_recode':out=live
            else:raise ValueError(kind)
            quality=(ALT_Q if kind=='nonmonotonic' else BASE_Q)[j]
            ok,b=cv2.imencode('.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,quality])
            check(ok,'reencode')
            yield cv2.imdecode(b,cv2.IMREAD_COLOR)

def evaluate(info,subset,data,kind,limits,prior,features):
    moments=timings(subset)
    matrix={mode:[] for mode in MODES}
    fingerprints={mode:[] for mode in MODES}
    for im in variant(data,kind):
        for mode,img in zip(MODES,(im,resize(im))):
            matrix[mode].append(cells(img,mode))
            fingerprints[mode].append(key(img))
    for mode in MODES:
        if kind=='original':
            features[mode].extend(matrix[mode])
        if len(subset)<6:
            continue
        old=first_cycle(*list(zip(*moments))[:2],fingerprints[mode])
        scores=triplets(subset,matrix[mode])
        check(len(scores)==4,'all triples')
        matched=info['section']=='low' and kind in CORE
        if matched:
            original=prior[info['stream'],moments[0][0],kind]
            check(int(original['last'])==moments[-1][0] and
                  int(original['full' if mode=='raw' else 'mini'])==int(old is not None)
                  and float(original['host_span_ms'])==(moments[-1][2]-moments[0][2])/1e6,
                  'prior content result or time disagreed')
        detail={f'{name}_{i+1}':v for i,pair in scores.items()
                for name,v in zip(('median','local'),pair)}
        yield dict(**info,first=moments[0][0],last=moments[5][0],mode=mode,kind=kind,
                   compare_prior=int(matched),old=int(old is not None),
                   **event(moments,scores,limits[mode]),**detail)

def run(folder):
    setup()
    check(digest(folder/'阈值.csv')==THRESHOLD,'unchanged B thresholds')
    limits={r['mode']:tuple(float(r[c]) for c in ['median_limit','local_limit']) for r in rows(folder/'阈值.csv')}
    stream=iter(sources())
    initial=next(stream)
    prior={(r['stream'],int(r['seq']),r['kind']):r for r in rows(PRIOR/'注入.csv')}
    previous={(r['stream'],int(r['seq'])):r for r in rows(PRIOR/'逐帧.csv')}
    signals=[];records=[];natural=[];indices=[]
    from itertools import chain
    for group,section,table in chain([initial],stream):
        print(group,section,len(table),flush=True)
        info=dict(split='B' if group.startswith('B') else 'D',stream=group,section=section)
        features={mode:[] for mode in MODES}
        for j in range(0,len(table),6):
            subset=table[j:j+6]
            data=[]
            for meta in subset:
                h,im=image(group,meta)
                if section=='low':
                    before=previous[group,meta['seq']]
                    check(before['jpeg']==h and int(before['stamp_ns'])==meta['raw_ns'] and
                          int(before['rx_ns'])==meta['host_ns'] and before['rgb']==key(im)
                          and before['area']==key(resize(im)),'previous images')
                indices.append(dict(**info,**meta,jpeg=h))
                data.append(im)
            cases=CORE+(EXTRA if j%24==0 else ()) if len(data)==6 else ('original',)
            for kind in cases:
                records.extend(evaluate(info,subset,data,kind,limits,prior,features))
        for mode in MODES:
            triples=triplets(table,features[mode])
            check(len(triples)==len(table)-2,'original continuity')
            flags=[]
            for i,p in triples.items():
                reason=detect(p,limits[mode])
                flags.append(bool(reason))
                signals.append(dict(**info,mode=mode,first=table[i-2]['seq'],last=table[i]['seq'],
                                 median=p[0],local=p[1],reason=reason))
            natural.append(dict(**info,mode=mode,frames=len(table),windows=len(flags),
                           suspicious=sum(flags),runs=sum(s and not t for s,t in zip(flags,[False]+flags)),
                           first=table[0]['seq'],last=table[-1]['seq'],
                           camera_s=(table[-1]['raw_ns']-table[0]['raw_ns'])/1e9,
                           host_s=(table[-1]['host_ns']-table[0]['host_ns'])/1e9,
                           min_median=min(i[0] for i in triples.values()),min_local=min(i[1] for i in triples.values()),
                           full_sixes=len(table)//6,tail=len(table)%6))
    check(len(indices)==2245 and sum(x['compare_prior'] for x in records)==1440,'coverage')
    # D supplies an extra sha256 field in the source index. Standardize output columns.
    for row in indices:row.pop('sha256',None)
    for name,results in [('来源',[dict(source=str(f),sha256=h) for f,h in INPUTS.items()]),
                      ('序号',indices),('连续三帧',signals),('自然画面',natural),('六帧',records)]:
        write(folder/(name+'.csv'),results)
    print('rows',len(records),flush=True)

if __name__=='__main__':
    run(Path(sys.argv[1]))
