"""Scoring stage only. Open the stored plant after both fit sets are sealed."""
from collections import Counter
from pathlib import Path
import numpy as np
import json,sys,hashlib
from s2r_scenecam.world import pose_at
from s2r_foresight.localize import xyh,pose,Room
from s2r_foresight.localize_score import errors
from .loc_frames import sha,require,load,read,save,extract,SITES,GROUPS,HOME
from .loc_search import NAMES,AXES

LOCK='02bdabc2212e52fdde38786a11f65f9fc60a9ec1d289fca8baf39ba418b7795f'

def verify(bundle):
    index=HOME/'输出.sha256'
    require(sha(index)==LOCK,'unsealed estimates')
    for line in index.read_text().splitlines():
        h,name=line.split('  ',1)
        local=Path(name).relative_to(HOME.relative_to(HOME.parents[2]))
        p=HOME/local if len(local.parts)==1 else bundle/local
        require(sha(p)==h,'prediction changed '+str(local))

def truth(c):
    path=c['path'];key=c['info']
    now=key['review_ms']
    doc=load(path.with_name('review.json'))
    item=doc['tasks'][key['task']]
    actual_goal=(*item[1],item[2])
    with np.load(path,allow_pickle=False) as f:
        q=f['plant'][:,:7]
        clocks=f['pairs']
        stop=xyh(q[now//20-1])
    # Timing for refused anchors is recorded after the estimates are sealed.
    serial=key['last_seq']
    rear=clocks[(clocks[:,0]>=serial-4)&(clocks[:,0]<=serial)&(clocks[:,1]==1)]
    require(len(rear)==5 and rear[-1,3]<=now and np.all(np.diff(rear[:,2])==100),'time support')
    timed=[]
    room=Room(c['scene'])
    rgb=path.parents[10]/(key['site']+'-rgb.npz')
    require(sha(rgb)==key['rgb'],'raw image archive')
    with np.load(rgb) as f:
        pixels=f['rgb'];info=f['clock']
    for seq,_,stamp,delivery,flag,copies in rear:
        shot=stamp+4
        j=int(shot)//20
        at=pose_at(q[j-2],q[j-1],1)
        k,=np.flatnonzero((info[:,0]==shot)&(info[:,1]==1))
        image=pixels[k]
        require(np.array_equal(image,room.frame(at,1)),'native rendering')
        record=dict(site=key['site'],group=key['group'],serial=int(seq),review_ms=now,
             rear_ms=int(stamp),delivered_ms=delivery,age_ms=now-int(stamp),delivery_lag_ms=delivery-stamp,
             front=int(info[k-1,3]),rear=int(flag),sha256=hashlib.sha256(image.tobytes()).hexdigest())
        if c['clocks']:require(record==c['clocks'][len(timed)],'matched pixels')
        timed.append(record)
    xy=xyh(at)
    j=int((rear[0,2]+4)//20)
    first=xyh(pose_at(q[j-2],q[j-1],1))
    return actual_goal,stop,xy,first,timed

def score_one(c,chosen):
    key=c['info'];site=key['site'];g=key['group']
    require([r['method'] for r in chosen]==list(NAMES),'models')
    require(all(r['trace']==key['trace'] for r in chosen),'same task')
    goal,stop,at,first,timed=truth(c)
    if c['targets'] is not None:require(np.allclose(goal,c['nominal'],rtol=0,atol=1.e-10),'anchor')
    move=errors(at,stop);drift=errors(first,at)
    rows=[]
    def mark(method,status,est=None,other=None):
        line=dict(site=site,group=g,task=key['task'],method=method,status=status,anchor=key['status'],
             review_ms=key['review_ms'],age_ms=timed[-1]['age_ms'],motion_mm=move[0],motion_deg=move[1],
             window_mm=drift[0],window_deg=drift[1],actual_x=stop[0],actual_y=stop[1],actual_yaw=np.degrees(stop[2]))
        if est is not None:
            ex=errors(est,at);err=errors(est,stop)
            line.update(x=est[0],y=est[1],yaw=np.degrees(est[2]),photo_mm=ex[0],photo_deg=ex[1],
             review_mm=err[0],review_deg=err[1])
            if other is not None:
                second=errors(other,stop)
                line.update(other_mm=second[0],other_deg=second[1],other_better=int(second[0]<err[0]))
        rows.append(line)
    mark('nominal','reference',goal)
    for r in chosen:
        def estimate(prefix):
            offset=tuple(float(r[prefix+k]) for k in AXES)
            return xyh(pose(c['scene']['size'][0],c['nominal'],offset))
        if not r['dx']:
            mark(r['method'],r['status'])
        else:
            mark(r['method'],r['status'],estimate(''),estimate('alt_') if int(r['distinct']) else None)
    return rows,timed

def summarize(rows):
    out=[]
    for method in ('nominal',*NAMES):
        allrows=[r for r in rows if r['method']==method]
        common=[r for r in allrows if r['anchor']=='available' and 'review_mm' in r]
        qualified=[r for r in common if r['status']=='fit']
        groups=[('common',common),('accepted',qualified)] if method!='nominal' else [('common',common),('all',allrows)]
        for subset,items in groups:
            row=dict(method=method,subset=subset,n=len(items),total=len(allrows))
            for field in ['review_mm','review_deg','photo_mm','photo_deg']:
                arr=np.array([r[field] for r in items])
                if len(arr):
                    for q,val in zip([50,90,95,100],np.percentile(arr,[50,90,95,100])):
                        row[field+'_p'+str(q)]=float(val)
            out.append(row)
    return out

def stage(folder,dev):
    poses=read(folder/'匹配.csv')
    records=[];all_times=[]
    for site in (['Z426'] if dev else SITES):
        for g in GROUPS:
            c=extract(site,g)
            data,clock=score_one(c,[r for r in poses if r['site']==site and r['group']==g])
            records.extend(data);all_times.extend(clock)
    save(folder/'评分.csv',records);save(folder/'分位.csv',summarize(records))
    save(folder/'评分时钟.csv',all_times)
    matched=[r for r in records if r['method']=='joint5' and 'review_mm' in r]
    lookup={(r['site'],r['group'],r['method']):r for r in records}
    wins={}
    for other in ('nominal','grid1','grid5','joint1'):
        baseline=[lookup[r['site'],r['group'],other] for r in matched]
        wins[other]={k:int(sum(a[k]<b[k] for a,b in zip(matched,baseline,strict=True))) for k in ('review_mm','review_deg')}
    counts={key:dict(Counter(r['status'] for r in poses if r['method']==key)) for key in NAMES}
    meta=dict(scope='offline_profile',dev=dev,device=False,release=False,review='REVIEW',
         slots=len(records)//5,verified_rear=len(all_times),maps=len({r['site'] for r in all_times}),
         comparison_n=len(matched),status=counts,improved_over=wins,
         frozen_results=LOCK,files={p.name:sha(p) for p in sorted(folder.glob('*.csv'))})
    with (folder/'摘要.json').open('x') as f:json.dump(meta,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('MATCH scores',meta['slots'],len(records),len(all_times),counts['joint5'])

if __name__=='__main__':
    bundle=Path(sys.argv[1]);verify(bundle)
    for group in ('开发','正式'):stage(bundle/group,group=='开发')
