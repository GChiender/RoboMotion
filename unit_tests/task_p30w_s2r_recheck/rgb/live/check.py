"""Independent consumer verifies event order using the archived monotonic clock."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
def records(path):
    return [json.loads(line) for line in path.open()]

def validate(path):
    meta=json.loads((path/'report.json').read_bytes())
    t0,t1=meta['start'],meta['end']
    phase=list(csv.DictReader((path/'ticks.csv').open(encoding='utf-8-sig')))
    assert len(phase)==80
    actual=records(path.parent/'实录巡检01/本场检测/frames.jsonl')
    original=records(path.parent/'交付复核01/current.jsonl')
    for mode in ('serial','async'):
        src=path/(mode+'.jsonl')
        profile=meta['score'][mode]
        assert hashlib.sha256(src.read_bytes()).hexdigest()==profile['sha256']
        rows=records(src)
        queued=records(path/(mode+'_queue.jsonl'))
        assert len(rows)==len(queued)==576
        last=0
        timeline=[]
        for k,(x,y) in enumerate(zip(rows,queued)):
            shift=x['origin']-x['base']
            assert x['batch']==y['batch']==k
            assert last<=x['infer']<=x['early']<=x['done']
            for j,v in enumerate(x['views']):
                m=actual[2*k+j]
                assert all(v[q]==m[q] for q in ('segment','idx','sequence','sha256','camera'))
                assert v['exact'] and v['first']==original[k]['views'][j]['first']
                assert all(v['full'][q]==m[q] for q in v['full'])
                assert m['host_rx_mono_ns']==x['due'][j]+shift
                assert x['due'][j]<=x['arr'][j]<=x['begin'][j]<x['end'][j]<=x['infer']
                timeline.append((x['begin'][j],x['end'][j]))
                if mode=='serial':assert x['begin'][j]>=max(last,max(x['arr']))
            last=x['done']
            for stage,ref in [('first','early'),('full','done')]:
                q=y[stage]
                t=x[ref]+shift
                assert q['ready_ns']==t and q['age_ns']==t-min(f['raw_estimate_ns'] for f in y['views'])
                assert bool(q['invalid'])==(q['age_ns']+q['conversion_ns']>250000000 or q['gap_ns']>250000000)
        timeline.sort()
        assert all(a[1]<=b[0] for a,b in zip(timeline,timeline[1:]))
        for stage in ('first','full'):
            counts=Counter()
            for r in phase:
                if r['mode']!=mode or r['stage']!=stage:continue
                i=0
                alive=True
                ticks=good=prefix=strict=0
                for t in range(t0+int(r['phase'])*1000000,t1,20000000):
                    valid=qual=True
                    while i<len(rows) and queued[i][stage]['ready_ns']<=t:
                        valid&=not queued[i][stage]['invalid']
                        qual&=queued[i]['strict_links']
                        i+=1
                    assert i>0
                    q=queued[i-1][stage]
                    valid&=not q['invalid'] and t-q['ready_ns']+q['age_ns']+q['conversion_ns']<=250000000
                    qual&=valid and queued[i-1]['strict_links']
                    alive&=valid
                    ticks+=1;good+=valid;prefix+=alive;strict+=qual
                assert (ticks,good,prefix,strict)==tuple(int(r[q]) for q in ('ticks','fresh_ticks','prefix_ticks','strict_ticks'))
                counts.update(ticks=ticks,good=good,strict=strict)
            s=profile[stage]
            assert counts['good']==s['points']['fresh_ticks'] and counts['strict']==s['strict_points']['fresh_ticks']
            print(mode,stage,dict(counts),'phases',s['points']['continuous'],'best',s['points']['longest'])
        print('strict failures',[q['batch'] for q in queued if not q['strict_links']])
        print('late output',[r['batch'] for r in queued if r['full']['invalid']])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    validate(Path(sys.argv[1]))
