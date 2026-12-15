"""Bind simulated planner requests and completed or interrupted receipts to their evidence."""
from pathlib import Path
from collections import Counter
import json,sys
from .context import HERE
from .grade import csv_out,read,sha,load,require,write

def receipt(a,r):
    p=a/r['source']
    require(p.is_relative_to(a/'三维') and p.resolve()==p and p.name=='trace.npz','path')
    d=p.parent.parent
    case=load(d/'case.json');events=load(p.with_name('review.json'))
    lights=sorted(p.parent.glob('station*.png'))
    require(sha(p)==case['npz']==r['trace'] and sha(p.with_name('review.json'))==case['decision']==r['log']
         and case['panel']==sha(d/'panel.jsonl') and case['lights']==[sha(x) for x in lights]
         and case['site']==r['site'] and case['name']==p.parent.name
         and (case['acks'],case['n'],case['ms'])==tuple(int(r[k]) for k in ['signed','steps','end_ms'])
         and case['end']==r['reason'] and case['model']=='sr9','identity')
    mode=case['mode']
    require(mode in ['gpt','hybrid'] and case['attempts'] in ([],['TIMEOUT','OK'] if mode=='hybrid' else ['OK']),'attempts')
    done=case['outcome']=='COMPLETED'
    require(done==bool(int(r['complete'])) and case['outcome'] in ['REVIEW','COMPLETED'],'status')
    replies=[u for u in events['replies'] if u['accepted']]
    require([u['index'] for u in replies]==list(range(len(replies))) and
        all(u['id'].startswith(case['graph']+':') for u in replies),'cursor')
    same={k:r[k] for k in ['batch','name','site','kind','trace']}
    row=dict(**same,provider=mode,offline=1,attempts=len(case['attempts']),fallback=int('TIMEOUT' in case['attempts']),
           outcome=case['outcome'],ack=len(replies),pictures=len(lights),case_sha=sha(d/'case.json'),route=case['route_sha'],
           evidence=case['panel'],device=0)
    items=[]
    for x in events['checks']:
        f=p.with_name('station'+str(x['station'])+'.png')
        require(f in lights,'missing panel')
        items.append(dict(**same,station=x['station'],ms=x['ms'],action=x['action_id'],expected=x['expected'],
            predicted=x['predicted'],correct=int(x['predicted']==x['expected']),
            ack=int(x['action_id'] in {u['id'] for u in replies}),source=f.relative_to(a).as_posix(),digest=sha(f)))
    require(sum(r['correct'] and r['ack'] for r in items)==int(r['panels']),'panel count')
    return row,items

def create(a,out):
    rows=read(a/'核验/任务.csv')
    groups=[receipt(a,r) for r in rows]
    old=load(HERE/'先导/回执.json')
    selected={tuple(r['job']):r for r in load(a/'三维/回执.json')}
    require(len(old)==8 and all(selected[tuple(r['job'])]==r for r in old),'pilot repeats')
    require(len(selected)==len(rows)==232,'all activities')
    out.mkdir()
    entries=[x[0] for x in groups]
    panels=[i for _,lines in groups for i in lines]
    csv_out(out/'调度.csv',entries);csv_out(out/'站点.csv',panels)
    write(out/'复跑.json',dict(repeats=len(old),pilot=sha(HERE/'先导/回执.json'),final=sha(a/'三维/回执.json'),
         panels=len(panels),ack=sum(x['ack'] for x in entries),provider=dict(Counter(x['provider'] for x in entries)),
         complete=sum(int(r['complete']) for r in rows),device=False))
if __name__=='__main__':create(Path(sys.argv[2]) if len(sys.argv)>2 else HERE,Path(sys.argv[1]))
