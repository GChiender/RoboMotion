"""Assess secondary resolution ablation only. Nothing here can authorize navigation."""
import sys,csv
from pathlib import Path
from collections import Counter
from s2r_rgb.inputs import require,write,sha,jsonl
from s2r_recheck.rgb_report import csv_write
from .camera_release import aligned,read_events
from .camera_score import diagnostic,compare,spread,window
from .camera_small import change


def compare_d(out):
    events=read_events(out)
    terminal=min(t for t,k in events if k.endswith('_terminal'))
    frames=jsonl(out/'frames.jsonl')
    reference=jsonl(out/'gpu.jsonl')
    result={};diff=[]
    for tag,native in [('start',reference[:600]),('tail',jsonl(out/'native_tail.jsonl'))]:
        small=jsonl(out/('small_'+tag+'.jsonl'))
        target={}
        for name,rows in [('native',native),('small',small)]:
            release=aligned(rows,frames,terminal)
            target[name]=diagnostic(rows,release)
            target[name]['ms20']=window(release,events,20)
        target['change']=compare(native,small)
        if tag=='tail':target['history_change']=compare(reference[5000:],native)
        saved=[]
        for x,y in zip(native,small,strict=True):
            saved.append((x['done']-x['infer'])-(y['done']-y['infer']))
            for v,w in zip(x['views'],y['views']):
                r=change(v['full'],w['full'])
                if any(r.values()):
                    diff.append(dict(seq=x['seq'],camera=v['camera'],sha256=v['sha256'],**r))
        target['paired_service_saved_ms']=spread(saved)
        target['faster']=sum(t>0 for t in saved)
        result[tag]=target
        print(tag,target['change'],target['paired_service_saved_ms'],target['faster'])
    if diff:csv_write(out/'D_differences.csv',diff)
    write(out/'D_alternate.json',result)


def history(out):
    raw=jsonl(out/'old_small.jsonl')
    require(len(raw)==4222,'old benchmark interrupted')
    batches=[r for j,r in enumerate(raw) if not j or r['batch']!=raw[j-1]['batch']]
    require(len(batches)==2112 and len(set(r['sha256'] for r in raw))>0,'batch identity')
    rooms=[r for r in raw if 'test' in r]
    require(len(rooms)==96,'labels incomplete')
    grades={name:sum((Counter(r[name]) for r in rooms),Counter()) for name in ('gold','test')}
    for r in grades.values():
        r['precision_pct']=100*r['hit']/(r['hit']+r.get('fp',0))
        r['recall_pct']=100*r['hit']/r['gt']
    delta=sum((Counter(change(r['original'],r['candidate'])) for r in raw),Counter())
    pairs=[b for b in batches if b['sidecount']==2]
    result=dict(frames=len(raw),batches=len(batches),labels=len(rooms),grades=grades,changed=delta,
                reference_alarm=sum(r['original']['alarm'] for r in raw),
                predicted_alarm=sum(r['candidate']['alarm'] for r in raw),
                pairs=len(pairs),processing_ms=spread([r['done']-r['infer'] for r in pairs]),
                throughput_with_decode_hz=len(batches)*1e9/(batches[-1]['done']-batches[0]['before']),
                sha256=sha(out/'old_small.jsonl'))
    print(result)
    write(out/'old_alternate.json',result)


if __name__=='__main__':
    (history if sys.argv[2]=='old' else compare_d)(Path(sys.argv[1]))
