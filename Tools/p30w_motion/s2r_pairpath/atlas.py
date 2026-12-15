"""Rebuild the offline map from the supplied archive and a local HTML template."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_pairpath/main'
ARMS = ('rx20', 'rx20p14', 'zeroDQ')
SITES = tuple(f'V{i}' for i in range(701,733))
SIX = ('V701','V702','V704','V709','V718','V730')
MS = 1_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root, name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def keyed(rows):
    table = {(r['site'],r['profile']):r for r in rows}
    expected = {(s,a) for a in ARMS for s in (SIX if a=='zeroDQ' else SITES)}
    require(set(table)==expected and len(table)==len(rows),'70-run matrix')
    return table


def timings(root):
    rows=read(root,'分析/阶段')
    require([int(r['seq']) for r in rows]==list(range(7,5301)),'D sequence')
    def ns(k):
        return np.array([round(float(r[k])*MS) for r in rows],np.int64)
    front,rear,ready=(np.array([int(r[k]) for r in rows],np.int64)
                      for k in ('oldest_raw_ns','latest_raw_ns','ready_ns'))
    service,margin,tail=map(ns,('post_rx','oldest_uncertainty','to_rx'))
    require(np.array_equal(front+ns('dq')+tail+service,ready) and
            np.all((rear>=front)&(rear-front<=10*MS)&(margin>=0)&(service>0)&(tail>=0)),
            'D stage decomposition')
    zero=rear+tail+service
    grid={r['arm']+'-'+r['phase_ms']:r for r in read(root,'分析/预算')}
    candidates={'zeroDQ':zero,'recorded':ready}
    candidates.update({f'rx{n}':front+n*MS+service for n in (10,12,14,15,20,25,30,35,40)})
    for key,times in candidates.items():
        for i in range(20):
            tick=((times[1:]+i*MS+20*MS-1)//(20*MS))*(20*MS)-i*MS
            age=tick-front[:-1]+margin[:-1]
            bad=np.flatnonzero(age>250*MS)
            score=grid[f'{key}-{i}']
            require(int(score['transitions'])==len(age) and int(score['gaps'])==len(bad)
                    and int(score['worst_seq'])==int(np.argmax(age)+8)
                    and round(float(score['longest_ms'])*MS)==int(age.max()) and
                    score['first_seq']==(str(int(bad[0]+8)) if len(bad) else ''),'D reference')
    # Each row is one transition to sequence index + 8, all arithmetic in ns.
    return np.column_stack((front[:-1]-margin[:-1],front[1:]+service[1:],zero[1:],ready[1:])).tolist()


def record(root,run,zone,checks,photos):
    local=root/'试验'/run['profile']/'4/ok'/run['site']
    raw=local/run['source']
    require(raw.name=='trace.npz' and raw.resolve().is_relative_to(local.resolve())
            and digest(raw)==run['trace'],'trace hash')
    visits=[]
    for k,c in enumerate(sorted(checks,key=lambda x:int(x['station'])),1):
        f=raw.with_name(f'station{k}.png')
        require(int(c['station'])==k and digest(f)==c['photo'],'station index')
        photos[c['photo']]=base64.b64encode(f.read_bytes()).decode('ascii')
        visits.append(dict(photo=c['photo'],at=int(c['at']),ack=int(c['ack']),
                           mm=round(float(c['error_mm']),2),deg=round(float(c['error_deg']),2)))
    pending=None
    if run['pending_station']:
        k=int(run['pending_station'])
        f=raw.with_name(f'station{k}.png')
        require(k==len(visits)+1<=3 and int(run['pending_ms'])<int(run['fault_ms'])
                and digest(f)==run['pending_photo'],'pending photo')
        photos[run['pending_photo']]=base64.b64encode(f.read_bytes()).decode('ascii')
        pending=dict(station=k,photo=run['pending_photo'],at=int(run['pending_ms']))
    end=int(run['end_ms'])
    require(len(visits)==int(run['visits'])<=3 and (not int(run['complete']) or len(visits)==3)
            and all(0<=v['at']<=v['ack']<=end for v in visits),'visits')
    with np.load(raw,allow_pickle=False) as data:
        q=data['plant'][:,:2]
        initial=data['warm'][-1,:2]
        require(len(q)*20==end and np.isfinite(q).all(),'trajectory')
        events=[int(run[k]) for k in ('block_ms','resume_ms','fault_ms') if run[k]]
        events.extend(v['ack'] for v in visits)
        events.append(int(float(zone['body_stop_ms'])))
        if pending:events.append(pending['at'])
        require(all(0<=t<=end and t%20==0 for t in events),'event timing')
        steps=np.unique([*range(0,end+1,200),*events,end])
        points=np.vstack((initial,q))[steps//20]
    keys=('complete','qualified','mode','reason','end_ms','home_mm','fault_ms','late_seq','zero_ms',
          'quiet_ms','travel_mm','max_age_ms','block_ms','resume_ms')
    fields={k:run[k] for k in keys}
    fields.update({k:zone[k] for k in ('gap_mm','exposure_ok','stop_ok','peak_depth_mm','body_stop_ms','cmd_stop_ms')})
    return dict(fields=fields,visits=visits,pending=pending,path=np.column_stack((steps,np.rint(points*1000))).astype(int).tolist())


def render(root):
    root=Path(root)
    bank=json.loads((root/'新布局.json').read_text(encoding='utf8'))['maps']
    runs=keyed(read(root,'巡检/执行'))
    zones=keyed(read(root,'巡检/横穿'))
    photos,items,stops={},{},{key:[] for key in runs}
    for row in read(root,'巡检/到站'):
        stops[row['site'],row['profile']].append(row)
    for site in SITES:
        room=bank[site]
        require(len(room['points'])==3 and room['id']==site,'map')
        groups={}
        for arm in ARMS:
            key=site,arm
            if key in runs:
                groups[arm]=record(root,runs[key],zones[key],stops[key],photos)
        items[site]=dict(room={k:room[k] for k in ('label','size','start','points','boxes')},runs=groups)
    source=json.dumps(dict(items=items,photos=photos,steps=timings(root),frames=sum(int(r['pixels']) for r in runs.values()),receipts=sum(map(len,stops.values()))),separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    return Path(__file__).with_name('pairpath.html').read_text(encoding='utf8').replace('__DATA__',source)


if __name__=='__main__':
    action=sys.argv[1]
    require(action in ('verify','build'),'build or verify')
    base=Path(sys.argv[2]) if len(sys.argv)>2 else HERE
    page=render(base)
    target=base/'巡检地图.html'
    if action=='build':
        with target.open('x',encoding='utf8') as f:
            f.write(page)
    require(page==target.read_text(encoding='utf8'),'atlas differs')
    print('MATCH 70',digest(target))
