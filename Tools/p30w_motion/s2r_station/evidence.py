"""Rebuild sensor-to-graph provenance and veto timing from frozen physical logs."""
from pathlib import Path
from math import isfinite
from PIL import Image
import numpy as np
from s2r_crossing.grade import read,csv_out
from s2r_jointpatrol.arrival_score import time_series
from s2r_jointloop.land import CALIBRATION,GeometryGate
from s2r_foresight.arrival_math import drift,limits
from s2r_lighting.rating import matched
from s2r_unseen.atlas import trace
from .contact import G,EVENTS,MODES,ROOT,SITES,signal,spec,gate
from .run import HERE,ROUTES,bank,plan,require,sha,load

def split(item):
    if not item['present']:return 'not_reached'
    v=item['angle']
    require(isfinite(v) and v>=0,'bad angle')
    return 'margin' if v<=4.3 else 'thin' if v<=5 else 'outside'

def terminal(log,t,step):
    rest=[z for z in log if z['ms']>=t]
    return bool(rest and rest[0]['ms']==t and all(z['status']=='REVIEW' and not z['permit']
        and z['requested']==step and not z['upstream'] and {'STOP','ALERT'}<=set(z['effects']) for z in rest))

def matrix(dest,expected):
    base=dest/G;d=dest/'核验'
    label=load(d/(G+'.json'))
    require(label['device'] is False and label['group']==G and label['design']==sha(base/'设计.json')
          and label['receipt']==sha(base/'回执.json') and load(base/'设计.json')==expected and
          label['missions']==len(expected['jobs']) and set(label['files'])=={G+'.csv',G+'签收.csv'},'matrix')
    for k,v in label['files'].items():require(sha(d/k)==v,'score')
    rs=read(d/(G+'.csv'));votes=read(d/(G+'签收.csv'))
    out={}
    for job,entry,r in zip(expected['jobs'],load(base/'回执.json'),rs,strict=True):
        s=r['site']
        require(entry['episode']==job and s==job[1] and s not in out and r['device']=='0','identity')
        p=dest/r['source'];f=p.with_name('review.json')
        require(p.resolve()==p and p.is_relative_to(base) and sha(p)==r['trace']==entry['rec']['record']['record']['trace']
            and sha(f)==r['log'] and sha(p.parent.parent/'case.json')==r['case_sha'],'trace')
        folder=next(k for k in p.parents if k.name=='lookout')
        for key in ('raw','stand','correction'):
            require(sha(folder/(s+'-'+key+'.npz'))==r[key],'motion')
        rgb=folder/'mask/alert'/(s+'-rgb.npz')
        require(sha(rgb)==r['rgb'],'frames')
        images=[v for v in votes if v['site']==s]
        doc=load(f)
        for c,v in zip(doc['checks'],images,strict=True):
            require(c['station']==int(v['station']) and c['ms']==int(v['time_ms']) and c['action_id']==v['action']
                and sha(p.with_name('station'+v['station']+'.png'))==v['image'] and v['trace']==r['trace'],'station')
        out[s]=(r,images,p,rgb,entry,folder)
    require(sum(len(x[1]) for x in out.values())==len(votes),'orphan votes')
    return out

def windows(label,s,scene,p):
    doc=load(p.with_name('review.json'))
    ob,req,cmd,depth,q=time_series(p)
    targets=[(i,t) for i,t in enumerate(doc['tasks']) if t[3]]
    require(len(targets)==3,'three stops')
    index,goal=targets[-1]
    records={}
    checks=GeometryGate(scene)
    for z,raw in zip(doc['geometry'],depth,strict=True):
        t=z['ms'];k=t//20;j=k-5
        require(t%20==0 and 0<=j<k<=len(ob) and np.allclose(z['prior'],ob[j,2:5],rtol=0,atol=1e-12),'frame')
        value=checks.check(t,dict(stamp_ms=t-100,depth_mm=raw,calibration=CALIBRATION),z['prior'],z['goal'])
        a,b=limits(value['error_m'],value['position_pad_m'],value['error_deg'],value['yaw_pad_deg'])
        require(value==z['result'] and (a and b)==value['allow'],'geometry')
        event,=(e for e in doc['events'] if e['ms']==t)
        i=event['requested']
        if i not in (index-1,index) or event['status']=='RUNNING':continue
        task=doc['tasks'][i]
        require(z['goal']==[*task[1],task[2]] and i not in records,'goal')
        records[i]=dict(present=1,ms=t,angle=value['error_deg']+value['yaw_pad_deg'],
             mm=(value['error_m']+value['position_pad_m'])*1000,accepted=int(event['status']=='STEP_DONE'))
    start,stop=(records.get(i,dict(present=0,ms=None,angle=None,mm=None,accepted=0)) for i in [index-1,index])
    change=None;shift=None;duration=None
    if stop['present']:
        l=start['ms']//20;h=stop['ms']//20
        require(h>l and not req[l:h].any() and not cmd[l:h].any(),'nonzero during inspection')
        change=drift(q[l,2],q[h,2]);shift=float(1000*np.linalg.norm(q[l,:2]-q[h,:2]))
        duration=(h-l)*20
    return dict(site=s,variant=label,step=index+1,arrived_ms=start['ms'],inspected_ms=stop['ms'],
       arrival_deg=start['angle'],arrival_mm=start['mm'],final_deg=stop['angle'],final_mm=stop['mm'],
       arrival_bucket=split(start),accepted=stop['accepted'],check_ms=duration,rotation_deg=change,shift_mm=shift,
       goal_x=goal[1][0],goal_y=goal[1][1],heading=goal[2],rechecked=len(depth))

def pair(job):
    s,scene,raw,alt=job
    r,a,p,rgb,*_=raw
    u,b,q,other,*_=alt
    require(r['provider']==u['provider'] and r['kind']==u['kind'],'not paired')
    x,y=windows(ROUTES[0],s,scene,p),windows(ROUTES[1],s,scene,q)
    require(abs(x['heading']-y['heading'])<1.e-8 and x['step']==y['step'],'heading')
    with np.load(p) as f,np.load(q) as h:
        compare=matched(f,h)
        same=compare['count'];step=x['step']-4
        for data in (f,h):
            ids=np.flatnonzero(data['observations'][:,1]==step)
            if len(ids):require(same>=ids[0],'drift before redirect')
        require(compare['difference'] in ('requested',None),'divergence')
    for one,two in zip(a[:2],b[:2],strict=True):
        require((one['image'],one['time_ms'])==(two['image'],two['time_ms']),'station mismatch')
    with np.load(rgb) as f,np.load(other) as h:
        n=int((f['clock'][:,0]<same*20).sum())
        require(n>0 and np.array_equal(f['clock'][:n],h['clock'][:n]) and
            np.array_equal(f['rgb'][:n],h['rgb'][:n]),'image alignment')
    def change(k):
        if x[k] is not None and y[k] is not None:return y[k]-x[k]
    record=dict(site=s,provider=r['provider'],baseline=r['trace'],extended=u['trace'],shared_ms=same*20,
       split=compare['difference'],identical_frames=n,before=int(r['qualified']),after=int(u['qualified']),
       source_reason=r['reason'],result_reason=u['reason'],arrival_change=change('arrival_deg'),final_change=change('final_deg'),
       position_change=change('final_mm'),duration_change=int(u['end_ms'])-int(r['end_ms']))
    return record,x,y

def check_stop(dest,s,info,event,mode):
    from tempfile import TemporaryDirectory
    r,v,p,_,entry,folder=info
    doc=load(p.with_name('review.json'))
    path=folder/(s+'-contact.json')
    require(sha(path)==entry['contact'] and r['provider']==mode,'link')
    z=load(path)
    require((z['mode'],z['event'],z['site'],z['device'])==(mode,event,s,False),'contact')
    log=z['decisions'];stamps=[]
    with TemporaryDirectory() as temp:
        cls,vision,again=gate.connect(s,signal(event))
        judge=cls.start(Path(temp)/'panel.jsonl')
        reader=vision(True)
        for i,(a,b) in enumerate(zip(log,v,strict=True),1):
            step=int(b['action'].split(':')[-1])
            require(a['slot']==i and a['step']==step and a['action']==b['action'] and
              a['captured']==int(b['time_ms']) and a['allow']==bool(int(b['accepted'])),'decision')
            with Image.open(p.with_name(f'station{i}.png')) as im:
                tag=reader.vote(im)
            require(tag==a['vote']==b['vote'],'tag')
            if judge.observe(a['captured'],step,a['action'],tag) and a['reason']!='pending':
                judge.consume(a['decision'],step,a['action'])
            stamps.append(dict(site=s,provider=mode,event=event,station=i,at_ms=a['captured'],
                decision_ms=a['decision'],delay_ms=a['decision']-a['captured'],photo=b['image'],classification=tag,
                truth=b['truth'],packets=len(a['samples']),approved=int(a['allow']),reason=a['reason'],action=b['action']))
        require(again==log and sha(judge.path)==sha(p.parent.parent/'panel.jsonl'),'station replay')
    denied=[a for a in log if not a['allow']]
    t=step=post=None
    if denied:
        fail,=denied
        t,step=fail['decision'],fail['step']
        require(int(r['review_ms'])==t and terminal(doc['events'],t,step) and
            r['reason']==fail['reason'] and not any(y['accepted'] and y['ms']>=t for y in doc['replies']),'latched stop')
        with np.load(p) as f:
            j=t//20
            require(not f['requested'][j:].any() and not f['command'][j:].any() and not f['observations'][j:,17].any(),'post-veto motion')
            post=len(f['command'])-j
            require(post>=30,'stop interval')
    return dict(event=event,provider=mode,site=s,trace=r['trace'],digest=entry['contact'],reason=r['reason'],
         panels=int(r['panels']),signed=int(r['signed']),fault_ms=t,step=step,disabled_ticks=post,
         stopped=int(bool(denied)),completed=int(r['complete']),passed=int(r['qualified']),alarm_signed=int(r['alarm_signed']),
         observed=len(log),withheld=len(denied)),stamps
