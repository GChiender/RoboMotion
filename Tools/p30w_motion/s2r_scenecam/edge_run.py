"""Index stored RGB rejection episodes without invoking a simulator or changing any permission."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import csv,hashlib,json,sys
import numpy as np
from .edge_eval import diagnose,link,controls

MAIN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_scenecam/main'
PINS={'空场':'95041b409dbae86f8b579ac03d4d26b4be4a61d79f357a28f2ea3de81165c012',
      '单穿':'dd534128b055884b810798b7870cb82ca0529952726a9e78c6ca40c44b49762c',
      '后向':'1a8f9a5a6825fb85fc795f51a55ec46de4b5b9cc9ce353faaa633da9eb481991'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def jobs():
    todo=[]
    for g,h in PINS.items():
        path=MAIN/g/'回执.json'
        if sha(path)!=h:raise ValueError('receipt')
        items=json.loads(path.read_bytes())
        if len(items)!=32 or len({r['episode'][1] for r in items})!=32:raise ValueError('missions')
        todo.extend((g,v) for v in items)
    return todo


def read(job):
    g,item=job
    batch,s,k=item['episode'][:3]
    base=MAIN/g/batch/'medium'/k/'lookout/mask/alert'
    file=base/(s+'-rgb.npz')
    path,=base.rglob(s+'_sr9_flat_clean/trace.npz')
    journal=path.with_name('review.json')
    d=json.loads(journal.read_bytes())
    events={r['ms']:r for r in d['events']}
    proof=item['rec']['record']['record']
    if sha(file)!=proof['exposure'] or sha(path)!=proof['trace']:raise ValueError('evidence')
    with np.load(path) as f:ob=f['observations'];req=f['requested']
    with np.load(path.parent.parent/'async.npz') as f:cap=f['capture']
    with np.load(file) as f:clock=f['clock'];rgb=f['rgb']
    seq=np.arange(len(rgb))
    if len(clock)!=2*(len(ob)*20//100+1) or not np.array_equal(clock[:,:2],
          np.column_stack((seq//2*100,seq%2))):raise ValueError('grid')
    bad=np.flatnonzero(clock[:,3]==2)
    alarm=np.flatnonzero(clock[:,3]==1)
    check=set([0,1,len(rgb)//2//2*2,len(rgb)//2//2*2+1,len(rgb)-2,len(rgb)-1,*alarm[:1]])
    results=[];starts=set();unclosed=None
    for j in sorted(check|set(bad)):
        t,cam,raw,vote=map(int,clock[j])
        a=diagnose(rgb[j])
        if a['raw']!=raw or a['vote']!=vote:raise ValueError('classifier')
        if vote!=2:continue
        num=t//100+6
        first=int(np.flatnonzero(ob[:,15]==num)[0])
        ms=first*20
        ready=float(cap[num,3])/1e6
        if not (ms-20<ready<=ms and cap[num,1]==t and cap[num,4+cam]==vote and
                ob[first,13+cam]==vote and ob[first,14-cam]==0 and ob[first,11] and
                not ob[first,12] and not ob[first,17] and not req[first].any()):raise ValueError('link')
        tag=link(ms,d['restarts'])
        span=None
        if tag=='start':
            span,=[u for u in d['restarts'] if u[0]==ms]
            if ms in starts or 'STOP' not in events[ms]['effects'] or 'RESUME' not in events[span[1]]['effects']:
                raise ValueError('restart')
            if ob[first:span[1]//20,17].any() or req[first:span[1]//20].any():raise ValueError('hold')
            starts.add(ms)
        if tag=='unlinked':
            if unclosed is None:
                if ('STOP' not in events[ms]['effects'] or events[ms]['status']!='HOLD' or
                    ob[first:,17].any() or req[first:].any() or d['events'][-1]['status']!='REVIEW'):
                    raise ValueError('not a terminal stop')
                unclosed=ms
                tag='terminal_start'
            else:tag='terminal_repeat'
        side=0 if a['six_l']>=a['six_r'] else 84
        patch=rgb[j,:,side:side+12].reshape(-1,3)
        colors,freq=np.unique(patch,axis=0,return_counts=True)
        modal=','.join(map(str,colors[freq.argmax()]))
        yellow=int(np.sum(np.all(patch==[232,180,81],axis=1)))
        trim=int(np.sum(np.all(patch==[54,68,83],axis=1)))
        louver=int(np.sum(np.all(patch==[52,76,88],axis=1)))
        results.append(dict(group=g,site=s,cam=cam,slot_ms=t,stamp_ms=t-4*cam,ready_ms=ready,
               first_ms=ms,link=tag,permitted_before=int(ob[first-1,17]),clear_sensor=int(ob[first,10]),
               resume_ms=span[1] if span else None,wait_ms=span[1]-ms if span else None,**a,
               edge_mode=modal,edge_count=int(freq.max()),yellow=yellow,trim=trim,louver=louver,
               pixels=hashlib.sha256(rgb[j].tobytes()).hexdigest()))
    row=dict(group=g,site=s,reason=d['reason'],images=len(rgb),extra_samples=len(check-set(bad)),
             invalid=len(bad),front=int((clock[bad,1]==0).sum()),rear=int((clock[bad,1]==1).sum()),
             offline=sum(v['offline']==2 for v in results),restarts=len(d['restarts']),
             linked=len(starts),terminal=unclosed,linked_ms=sum(r[1]-r[0] for r in d['restarts'] if r[0] in starts),
             trace=path.relative_to(MAIN).as_posix(),rgb=proof['exposure'],trace_sha=proof['trace'],review=sha(journal))
    return row,results


def main(folder):
    with ProcessPoolExecutor(3) as pool:result=list(pool.map(read,jobs()))
    rows=[r for r,_ in result]
    events=[r for _,a in result for r in a]
    folder.mkdir(exist_ok=True)
    for title,data in [('任务',rows),('无效帧',events),('反例',controls())]:
        with (folder/(title+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for g in [*PINS,'all']:
        r=[v for v in rows if g in ('all',v['group'])]
        print(g,len(r),sum(bool(x['invalid']) for x in r),{k:sum(x[k] for x in r) for k in
             'images extra_samples invalid front rear offline restarts linked linked_ms'.split()})
    for key in ('reason','link','offline','clear_sensor','permitted_before'):
        print(key,Counter(r[key] for r in events))


if __name__=='__main__':main(Path(sys.argv[1]))
