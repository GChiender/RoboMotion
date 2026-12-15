"""Read-only audit of recorded first-station transactions and synthetic secondary observations."""
from hashlib import sha256
import json
from collections import Counter
import numpy as np
from s2r_obstruction.route import near,RADIUS,EPS
from s2r_obstruction.optic import read_rgb
from .patrol import HERE,panel
from .guard_depth import footprint,project
from .guard_play import Probe,overlay
from .frame_delay import sha,require

CASES=(('normal',None,None),('reported',560,560),('boundary',560,600),('late',560,620),
       ('hidden',560,None),('last',580,None),('blind',581,None),('joint_miss',560,None),
       ('replay',None,None),('other_job',None,None),('late_frame',None,None),('loss',None,None),
       ('occlusion',None,None),('missing_block',560,None),('low',560,None),('narrow',560,None),
       ('false_alarm',None,None))

def digest(a):
    return sha256(a.tobytes()).hexdigest()

def replay(row):
    site,arm,mode,delay,(meta,scene,cfg),idx=row
    folder=HERE/'巡检'/arm/(site+'_'+mode)
    require((arm,mode)==('normal','stable'),'base')
    doc=json.loads((folder/'log.json').read_text())
    delivery=json.loads((folder/'receipts.json').read_text())
    require(doc['site']==site and doc['mode']==mode and doc['offline'] is True
            and doc['hardware'] is False and not doc['changes'],'record')
    require((delivery['arm'],delivery['index'],delivery['delay'])==(arm,idx,delay),'timing')
    board=doc['boards'][0]
    start=board['start']
    due=start+600
    require(board['ms']==due and board['decision']=='go','opening')
    with np.load(folder/'trace.npz',allow_pickle=False) as package:
        control,sensors=package['control'],package['sensors']
    q=control[(control[:,0]>=start)&(control[:,0]<due)]
    s=sensors[(sensors[:,0]>=start)&(sensors[:,0]<=due)]
    require(np.array_equal(q[:,0],np.arange(start,due,20)) and np.all(q[:,2:8]==0),'control')
    require(np.array_equal(s[:,0],np.arange(start,due+20,20)) and
            np.all(s[:,5]==1) and np.all(s[:,7]==0),'hold and version')
    with np.load(folder/'sign.npz',allow_pickle=False) as package:
        images=package['rgb']
    received=[]
    require(len(images)==len(delivery['rows'])==len(board['captures'])==3,'trio')
    for i,(image,r,ack) in enumerate(zip(images,board['captures'],delivery['rows'],strict=True)):
        cap=start+100*i
        ready=cap+delay
        require(ack['ready']==ready<=due and ack['captured']==r['ms']==cap and
                ack['revision']==r['version']==0 and ack['still'] is True,'clock')
        word=read_rgb(image)['reading']
        require(digest(image)==r['hash'] and word==r['reading']==ack['word']
                and ack['count']==i+1 and ack['decision']=='hold','sign')
        received.append((ready,cap,ack['revision'],word))
    steps=[e for e in doc['events'] if start<=e['ms']<=due]
    require([e['ms'] for e in steps]==list(range(start,due+1,200))
            and [e['status'] for e in steps]==['RUNNING','RUNNING','STEP_DONE','ACCEPTED']
            and all(e['job']==steps[0]['job'] and e['stopped'] is True for e in steps),'events')
    leg=doc['plans'][0]['legs'][1]
    require(cfg['normal']['result']['legs'][1]==leg,'route')
    mask=footprint(scene['size'],leg)
    key=sha256(json.dumps([site,steps[0]['job'],start,leg]).encode()).hexdigest()
    frames={}
    records=[]
    obstacle,=cfg['detour']['extra']
    a,b,c,d,h=obstacle
    require(abs(c-a-.10)<1e-7 and abs(d-b-.10)<1e-7 and h==1.,'block dimensions')
    u,v=(round((a+c)*20)/40,round((b+d)*20)/40)
    shapes=dict(free=[],block=[obstacle],low=[[a,b,c,d,.04]],
                narrow=[[u-.0025,v-.0025,u+.0025,v+.0025,1.]])
    for name,extra in shapes.items():
        boxes=scene['boxes']+extra
        # Geometry verifies fixture placement. Never pass it to commit().
        require((near(dict(scene,boxes=boxes),leg)<RADIUS-EPS)==bool(extra),'fixture')
        seq=[]
        for j in range(3):
            seed=int(meta['grid_cm'][:8],16)+j
            image=project(scene['size'],boxes,seed)
            records.append(dict(site=site,image=name+str(j),seed=seed,captured_ms=540+20*j,
                             ready_ms=560+20*j,sha256=digest(image)))
            seq.append(image)
        frames[name]=seq
    p=Probe(key,steps[0]['job'],start,received,steps[-1],mask,frames)
    scope=dict(site=site,label=meta['label'],shape=meta['shape'],scope=key,start=start,delay=delay,
               index=idx,mask_cells=int(mask.sum()),log_sha=sha(folder/'log.json'),trace_sha=sha(folder/'trace.npz'),
               receipt_sha=sha(folder/'receipts.json'),rgb_sha=sha(folder/'sign.npz'))
    return p,scope,records

def matrix():
    sites=[]
    records=[]
    decisions=[]
    sweep=[]
    counts=Counter()
    for row in panel():
        if row[1]!='normal':continue
        probe,info,images=replay(row)
        site=info['site']
        sites.append(info)
        records.extend(images)
        for name,change,report in CASES:
            r=overlay(probe,name,change,report)
            require(r['matched']==int(r['primary']=='go'),'recorded grant')
            decisions.append(dict(site=site,**r))
        for t in range(201,601):
            result=overlay(probe,'hidden',t,None)
            counts[t]+=result['false_go']
            sweep.append(dict(site=site,ms=t,primary=result['primary'],secondary=result['decision'],
                              hits=result['hits'],wrong=result['false_go']))
    require(len(sites)==len({r['shape'] for r in sites})==34,'coverage')
    summary=[]
    for name,_,_ in CASES:
        group=[r for r in decisions if r['case']==name]
        total=lambda key:sum(r[key] for r in group)
        summary.append(dict(case=name,n=len(group),base_go=sum(r['primary']=='go' for r in group),
                   base_wrong=total('unsafe_primary'),approved=sum(r['decision']=='go' for r in group),
                   wrong=total('false_go'),excess=total('extra_hold')))
    return sites,records,decisions,sweep,summary,counts
