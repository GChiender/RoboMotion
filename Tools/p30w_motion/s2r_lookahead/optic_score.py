"""Retrospective challenge. Current labels never enter model decisions."""
import csv,json,sys
from pathlib import Path
from . import optic_gpu as gpu,optic_stop as stop,optic_pixels as pix
from s2r_rgb.inputs import require,sha,write,jsonl
from collections import defaultdict

def count(rows):
    main=[q for q in rows if q['group']=='main']
    pos=[q for q in rows if q['obstacle'] or q.get('occupied')]
    clear=[q for q in main if q['clear']]
    groups=defaultdict(list)
    for q in main:groups[q['batch']].append(q)
    pairs=[pair for pair in groups.values() if len(pair)==2 and any(r['obstacle'] or r['occupied'] for r in pair)]
    return dict(n=len(rows),main=len(main),positive_scene=sum(q['obstacle'] for q in rows),
        negative_scene=sum(not q['obstacle'] for q in rows),
        fn_scene=sum(q['obstacle'] and not q['scene'] for q in rows),
        fp_scene=sum(not q['obstacle'] and q['scene'] for q in rows),
        occupied=sum(bool(q['occupied']) for q in main),miss_person_risk=sum(bool(q['occupied']) and not q['person_risk'] for q in main),
        boxes=sum(q['people_gt'] for q in main),miss_box=sum(q['people_gt']-q['matches'] for q in main),
        extra_box=sum(q['extra'] for q in main),risk=len(pos),miss=sum(not q['alarm'] for q in pos),
        residual=sum(not q['alarm'] and not q['obstructed'] for q in pos),
        clear=len(clear),clear_alarm=sum(q['alarm'] for q in clear),
        clear_held=sum(int(q['alarm'] or q['obstructed']) for q in clear),
        pairs=len(pairs),pair_miss=sum(not any(q['alarm'] for q in pair) for pair in pairs),
        pair_residual=sum(not any(q['alarm'] or q['obstructed'] for q in pair) for pair in pairs))

def table(out,name,rows):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def study(src):
    pred=src/'识别/逐帧.jsonl'
    meta=json.loads((src/'识别/复测.json').read_bytes())
    raw=json.loads((src/'读取.json').read_bytes())
    require(meta['script']==sha(Path(gpu.__file__)) and raw['script']==sha(Path(pix.__file__))
            and meta['digest']==sha(pred) and raw['D']==sha(src/'画面特征.jsonl')
            and raw['C']==sha(src/'压力特征.jsonl'),'lineage')
    batches,ann,archive=gpu.corpus()
    observed={(q['sha256'],q['mode']):q for q in jsonl(pred)}
    stats={(q['sha256'],q['mode']):q for q in jsonl(src/'压力特征.jsonl')}
    require(len(observed)==meta['records']==1032 and len(stats)==1008,'coverage')
    rows=defaultdict(list)
    for k,l in ann.items():
        main=l['group']=='main'
        for mode in ('archive',*gpu.MODES):
            case='clean' if mode=='archive' else mode
            q=observed[k,case]
            v=stats[k,case]
            require(q['old_hash']==v['old_hash'] and q['camera']==l['camera'] and q['age_ms']>0,'identity')
            z=gpu.metrics(archive[k]['V10'],l) if mode=='archive' else q['result']
            r=dict(mode=mode,group=l['group'],segment=l['segment'],idx=l['idx'],camera=l['camera'],batch=q['batch'],
                   sha256=k,old_hash=q['old_hash'] if mode=='old20' else None,
                   age_ms=q['age_ms'] if mode=='old20' else 0,obstacle=int(l['obstacle']),
                   occupied=int(l['occupied']) if l.get('occupied') is not None else None,clear=int(l['clear']) if main else None,
                   people_gt=len(l['people']) if main else None,**z,obstructed=v['obstructed'],edge=v['edge'])
            if not main:
                for f in ('matches','linked','extra','ignored'):r[f]=None
            rows[mode].append(r)
    summary={}
    slices=[]
    for m,rr in rows.items():
        summary[m]={g:count([q for q in rr if q['group']==g]) for g in ['main','restart']}
        segs=sorted({q['segment'] for q in rr})
        for scope,spans in [('segment',[(s,s) for s in segs]),('block',[(60,66),(150,159),(200,207),(219,221)])]:
            for a,b in spans:
                part=[r for r in rr if a<=r['segment']<=b]
                slices.append(dict(mode=m,scope=scope,first=a,last=b,**count(part)))
    require(len(slices)==288,'slices')
    base=[dict(q,**{'archive_'+k:p[k] for k in ('alarm','scene','matches','person_risk','extra')})
          for q,p in zip(rows['clean'],rows['archive'],strict=True)]
    faults=sum((rows[m] for m in gpu.MODES[1:]),[])
    return base,faults,slices,summary

def run(src,out):
    base,faults,slices,summary=study(src)
    rows,groups=stop.inspect(src)
    for name,rr in zip(('逐对','停后窗口','标注帧','故障','分段'),(rows,groups,base,faults,slices),strict=True):
        table(out,name,rr)
    write(out/'核验.json',dict(mother=stop.MOTHER_SHA,actions=stop.ACT_SHA,full=pix.FULL_SHA,frame=pix.FRAME_SHA,
         c=summary,windows=groups,quiet=sum(q['quiet'] for q in rows),candidate=sum(q['candidate'] for q in rows),
         confirmed_clear=None))
    from .optic_report import report
    (out/'所见与净空.md').open('x').write(report(rows,groups,base,faults,slices,summary))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
