"""Recompute motion and receipts directly from new runs, including incomplete and rejected actions."""
import sys,json,hashlib
from pathlib import Path
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import numpy as np
from s2r_reentry import grade as previous
from s2r_crossing.grade import read,csv_out
from . import newworld,fixtures,trial,credit
from .trial import sha,require,run,load,HERE
from .context import write

GROUPS={'原段':24,'短段':24,'突现':8,'新图':36,'面板':40,'净空':20}

def plan(group):
    require(group in GROUPS,'group')
    if group=='新图':return newworld.design()
    if group=='面板':return fixtures.design()
    if group=='净空':return credit.design()
    return trial.design(group)

def audit_panel(row,path,doc):
    f=path.parent.parent
    log=[json.loads(line) for line in (f/'panel.jsonl').read_text().splitlines()]
    require(log[0]==dict(kind='started',version=1),'start record')
    done={r['id']:r for r in doc['replies'] if r['accepted']}
    name=row['batch'];s=row['site']
    program=fixtures.source(s,name)
    camera=fixtures.Reader(name.startswith('guard_'))
    checks=doc['checks'];require(1<=len(checks)<=3,'no views')
    entries=[]
    pos=1
    for c,meta,im in zip(checks,program,fixtures.frames(program)):
        i=meta['n'];aid=c['action_id'];p=path.parent/('station%d.png'%i)
        with Image.open(p) as actual:
            require(actual.mode=='RGB' and actual.size==im.size and actual.tobytes()==im.tobytes(),'pixels')
            vote=camera.vote(actual)
        require(c['station']==i and c['expected']==meta['expected'] and c['predicted']==vote and
                c['variant']==meta['variant'] and c['fixture_seed']==meta['seed'],'panel identity')
        tag=log[pos];pos+=1
        require(tag['action']==aid and tag['ms']==c['ms'] and tag['step']==int(aid.split(':')[-1]),'binding')
        if vote=='normal':
            require(tag['kind']=='normal' and aid in done,'no approval')
            k=log[pos];pos+=1
            require(k['kind']=='consumed' and k['action']==aid and k['step']==tag['step'] and
                done[aid]['ms']==k['ms'] and 0<=k['ms']-c['ms']<=3000,'wrong receipt')
        else:
            why='panel_alarm' if vote=='alarm' else 'panel_unreadable'
            require(tag['kind']=='review' and tag['reason']==why==row['reason'] and aid not in done and i==len(checks),'rejection')
            require(all(z['ms']<c['ms'] for z in done.values()),'approval after rejection')
        entries.append(dict(batch=name,site=s,station=i,variant=meta['variant'],truth=meta['expected'],vote=vote,
             time_ms=c['ms'],accepted=int(aid in done),alarm_signed=int(aid in done and meta['expected']=='alarm'),
             normal_blocked=int(aid not in done and meta['expected']=='normal'),seed=meta['seed'],trace=row['trace'],
             image=sha(p),pixels=hashlib.sha256(im.tobytes()).hexdigest(),action=aid))
    require(pos==len(log) and len(list(path.parent.glob('station*.png')))==len(entries),'panel count')
    return entries

def check_time(ms):
    return int(ms is not None and 0<=ms<8000)

def audit_graph(row,path,doc,item):
    mode=row['mode'];site=row['site']
    batch,s,k,*_=item['episode']
    file=next(p/(s+'-visible.json') for p in path.parents if (p/(s+'-visible.json')).is_file())
    require(sha(file)==row['messages_sha'],'message evidence')
    info=load(file);events=doc['events']
    phases={t:phase for t,_,phase,_,_ in info['audit']}
    hits=[];holds=[]
    for z in events:
        t=z['ms']
        if mode=='forecast':
            before=z['clear_input'];after=z['clear_delegated']
            require(z['early_phase']==phases[t] and after==(before and phases[t] in ('free','held')),'veto state')
            if phases[t] in ('watch','review'):
                require(z['status'] in ('HOLD','REVIEW') and 'STOP' in z['effects'] and not z['upstream']
                    and not z['permit'] and not z['done'] and not z['current_clear'],'graph still granting')
                hits.append(t)
        if z['status']=='HOLD' and t>=3000:holds.append(t)
    locked=[z for z in events if z['status']=='REVIEW']
    review=locked[0]['ms'] if locked else None
    require(not locked or (locked==[z for z in events if z['ms']>=review] and all(
       not z['permit'] and not z['upstream'] and {'STOP','ALERT'}<=set(z['effects']) for z in locked)),'review latch')
    with np.load(path) as z:
        o=z['observations'];q=z['plant'];cmd=z['command']
        blocked=np.flatnonzero(o[:,7]>.5)
        first=int(blocked[0])*20 if len(blocked) else None
        if review is not None:
            i=review//20
            require(not o[i:,17].any() and not z['requested'][i:].any(),'post rejection request')
            require(not cmd[i:].any(),'post rejection command')
            require(np.hypot(*q[-1,7:9])<=.01 and abs(q[-1,12])<=.05,'unstable after review')
    start=holds[0] if holds else None
    resume=row['resume_ms']
    if resume is not None:
        require(first==doc['restarts'][0][0] and start is not None and start<=first and resume-first<8000,'local clock')
        require(all(not e['upstream'] for e in events if start<=e['ms']<resume),'graph gap')
    if row['reason']=='hold_timeout':require(review==first+8000,'expired hold')
    if row['reason']=='action_timeout':
        accepted=[z['ms'] for z in events if z['status']=='ACCEPTED']
        require(30000<=review-accepted[-1]<30200,'action budget')
    def span(t):
        if t is None:return None
        return (resume if resume is not None else review if review is not None else row['end_ms'])-t
    local=span(first);up=span(start);full=span(row['wide_ms'])
    empty=row['kind']=='avoid_clear'
    row.update(graph_hold_ms=start,local_hold_ms=first,relay_ms=hits[0] if hits else None,review_ms=review,
        graph_span_ms=up,local_span_ms=local,alert_span_ms=full,graph8=int(row['passed'] and (empty or check_time(up))),
        alert8=int(row['passed'] and (empty or check_time(full))))

def score(args):
    root,d,item=args
    batch=item['episode'][0]
    with (newworld.scene(batch) if root.name in ('新图','净空') else nullcontext()):
        r=previous.images(root,d,item)
    p=root.parent/r['source']
    j=load(p.with_name('review.json'))
    audit_graph(r,p,j,item)
    if root.name=='净空':
        for e in j['events']:
            s,b,u,accepted=e['credit']
            require(accepted==credit.clear(e['ms'],e['signal']['clearance_confirmed'],s,b,u),'extra credit clock')
            if s and b and not accepted:
                require(not e['permit'] and 'RESUME' not in e['effects'],'clear before confirmation')
        for b,t,u in j['restarts']:require(t-u>=2500 and t-b<8000,'local extra time')
    photos=audit_panel(r,p,j) if root.name=='面板' else []
    return r,photos

def evaluate(root,out,n):
    group=root.name
    spec=plan(group)
    require(load(root/'设计.json')==spec,'design')
    saved=load(root/'回执.json')
    require([v['episode'] for v in saved]==spec['jobs'] and len(saved)==GROUPS[group],'roster')
    jobs=[(root,spec['cases'][v['episode'][0]],v) for v in saved]
    with ProcessPoolExecutor(n) as pool:result=list(pool.map(score,jobs))
    require(spec==plan(group),'inputs changed')
    rows=[r for r,_ in result];raw=[p for _,ps in result for p in ps]
    out.mkdir(exist_ok=True)
    files={group:rows}
    if group=='新图':files['布局']=spec['table']
    if raw:files['签收']=raw
    hashes={}
    for name,tab in files.items():
        f=out/(name+'.csv')
        csv_out(f,tab);hashes[f.name]=sha(f)
    write(out/(group+'.json'),dict(group=group,device=False,files=hashes,design=sha(root/'设计.json'),
        receipt=sha(root/'回执.json'),exposures=sum(r['exposures'] for r in rows),missions=len(rows)))
if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
