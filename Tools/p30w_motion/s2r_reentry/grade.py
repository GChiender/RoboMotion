"""Re-render frames at the sampled poses, validate receipt, clock and all five motion signals."""
import sys,json
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_crossing import grade as csvio,metrics,ledger
from . import arrival,formal,novel,run
from .run import HERE,sha,load,write,old,feed,require

NAMES={'先导':'pilot','三维':'matched','突现':'truncated','留出':'unseen','短段':'short'}
TABLE={'先导':'先导','三维':'主组','突现':'突现','留出':'留出','短段':'短段'}
def design(stage):
    if stage=='pilot':return run.generate('pilot')
    if stage=='unseen':return novel.design()
    if stage=='short':
        from . import short
        return short.design()
    return formal.design(stage)

def images(root,d,item):
    batch,s,k,mode,deg,height,restrict=item['episode']
    rec=item['rec'];j=rec['job']
    require(j==[batch,'medium',s,k,'lookout'],'identity')
    loc=old.folder(root,j)/k/'lookout'
    pose=loc/(s+'-wide.npz')
    msg=loc/(s+'-visible.json')
    require(sha(pose)==item['poses'] and sha(msg)==item['events'],'image evidence')
    log=load(msg);rows=log['frames']
    p,=loc.glob('mask/alert/**/'+s+'_sr9_flat_clean/trace.npz')
    doc=load(p.with_name('review.json'))
    cls=run.Images if root.name=='先导' else formal.SameFrame
    im=cls(d,s,k,deg,height,restrict)
    try:
        require(im.extended==item['extended'] and im.r.digest==item['geometry'],'camera changed')
        with np.load(p) as z,np.load(pose) as f:
            q=f['q'];pix=f['pixels']
            order=[int(im.r.m.joint(key).qposadr[0]) for key in z['axis']]
            plant=z['plant']
            require(tuple(order)==im.r.order and q.shape==(len(rows),23) and len(rows)==item['captures']==len(pix),'camera axes')
            ticks=np.array([feed.pose_clock(-120+50*i) for i in range(len(q))])
            require(ticks[-1]<=len(plant)*20<=ticks[-1]+80,'capture coverage')
            idx=ticks[ticks>0]//20-1
            np.testing.assert_array_equal(q[ticks>0,:7],plant[idx,:7])
            np.testing.assert_array_equal(q[ticks>0][:,order],plant[idx,13:29])
            for t,u in zip(ticks,q):im.capture(int(t),u)
            require(im.frames==rows and [h for _,h in im.photos]==pix.tolist(),'pixels')
    finally:im.r.render.close()
    bus=run.Bus(s,mode,rows)
    packets=[]
    events={e['ms']:e for e in doc['events']}
    veto=grant=None;veto_ticks=0
    for t,*_ in log['audit']:
        packets.extend(bus.read(t))
        if t in events:
            e=events.pop(t)
            if mode=='forecast':
                ok=bus.guard.permit(t,'RESUME' in e['effects'] and e['proof']=='relocalized')
                require(e['forecast']==bus.guard.phase and e['permit']==(e['pre_forecast'] and ok) and
                        e['pre_forecast']<=e['original']<=e['upstream'],'new authority')
                if e['pre_forecast'] and not e['permit']:
                    veto_ticks+=1
                    if veto is None:veto=t
                if veto is not None and e['permit'] and grant is None:grant=t
            else:require('forecast' not in e,'wrong adapter')
    require(not events and bus.audit==log['audit'] and
        all(u[0]==20*i and u[-1] is None for i,u in enumerate(bus.audit)),'message time')
    def first(column):
        return next((20*((r[2]+19)//20) for r in rows if r[column]),None)
    ms=3648 if im.extended else 1648
    with patch.object(metrics,'packets',lambda *_:iter(packets)),patch.object(metrics,'world',arrival.world),patch.object(metrics,'approach',lambda _:ms):
        r=metrics.assess(root,d,rec)
    require(r['warning_ms']==(first(5) if mode=='direct' else first(3)),'first alert')
    base=p.parent.parent
    case=load(base/'case.json');res=load(base/'result.json')
    require(res['surface']=='DW' and res['meta']['angle']==-2.25 and res['meta']['strip'] and
        case['site']==s and case['model']=='sr9' and res['npz']==case['npz']==r['trace'] and
        case['decision']==r['log'] and case['panel']==sha(base/'panel.jsonl') and
        case['lights']==[sha(x) for x in sorted(p.parent.glob('station*.png'))],'evidence')
    require(case['mode'] in ('gpt','hybrid') and case['attempts'] in ([],['TIMEOUT','OK'] if case['mode']=='hybrid' else ['OK'])
        and case['acks']==r['signed'] and case['n']==r['steps'] and case['ms']==r['end_ms'] and
        case['outcome']==('COMPLETED' if r['complete'] else 'REVIEW') and case['end']==r['reason'],'receipt')
    if root.name=='三维':ledger.receipt(root.parent,r)
    watch=next((u[0] for u in bus.audit if u[2]=='watch'),None)
    near=first(3);wide=first(5)
    r.update(mode=mode,extended=int(im.extended),deg=deg,height=height,exposures=len(rows),
             near_ms=near,wide_ms=wide,outer_ms=first(7),center_ms=first(8),veto_ms=veto,grant_ms=grant,
             veto_ticks=veto_ticks,first_watch_ms=watch,entered=int(r['entry_ms']!=None),
             preview_ms=None if None in (near,wide) else near-wide,provider=case['mode'],attempts=len(case['attempts']),
             fallback=int('TIMEOUT' in case['attempts']),case_sha=sha(base/'case.json'),route=case['route_sha'],
             outcome=case['outcome'],images_sha=item['poses'],messages_sha=item['events'])
    print(root.name,batch,s,k,r['reason'],r['entry_ms'],r['body_fixed_ms'],r['passed'],flush=True)
    return r

def check(root,out,n):
    stage=NAMES[root.name]
    spec=design(stage)
    require(spec==load(root/'设计.json'),'manifest')
    saved=load(root/'回执.json')
    require([x['episode'] for x in saved]==spec['jobs'],'order')
    tasks=[(root,spec['cases'][x['episode'][0]],x) for x in saved]
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(score,tasks))
    require(spec==design(stage),'inputs changed')
    out.mkdir(exist_ok=True)
    target=out/(TABLE[root.name]+'.csv')
    csvio.csv_out(target,rows)
    if stage=='unseen':csvio.csv_out(out/'布局.csv',spec['table'])
    receipt(root,target,rows)

def receipt(root,target,rows):
    stage=NAMES[root.name]
    require(len(rows)==len(load(root/'回执.json')) and [int(r['exposures']) for r in rows]==[m['captures'] for m in load(root/'回执.json')],'scope')
    write(target.with_suffix('.json'),dict(group=stage,design=sha(root/'设计.json'),receipt=sha(root/'回执.json'),
        report=sha(target),exposures=sum(int(x['exposures']) for x in rows),missions=len(rows),device=False))

def score(args):return images(*args)
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
