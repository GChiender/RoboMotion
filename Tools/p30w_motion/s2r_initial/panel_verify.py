"""Audit panel decisions against archived physics, labels, ledger, and injected restart attempts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys,csv,math
from hashlib import sha256

import numpy as np
from PIL import Image

from .panel_loop import Guard,Session,sim,COVERS


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for blob in iter(lambda:f.read(1048576),b''):h.update(blob)
    return h.hexdigest()


def need(condition,why):
    if not condition:raise ValueError(why)


def read(p):return json.loads(p.read_text())


def stopped(q,first,last):
    if not 24<=first<=last<len(q):return False
    window=q[first-24:last+1]
    return bool(np.isfinite(window).all() and np.hypot(window[:,7],window[:,8]).max()<=.01
                and np.max(np.abs(window[:,12]))<=.05)


def holds(events,t,idx):
    after=[e for e in events if e['ms']>=t]
    if (not after or after[0]['ms']!=t or after[-1]['ms']-t<600 or
            [e['ms'] for e in after]!=list(range(t,after[-1]['ms']+1,200))):return False
    return all(e['index']==idx and e['status']=='REVIEW' and not e['permit'] and not e['complete']
               and not e['done'] and {'STOP','ALERT'}<=set(e['effects']) for e in after)


def challenge(journal,why):
    gate=Guard.restore(journal)
    need(gate.reason==why,'restore lost cause')
    start=digest(journal)
    bridge=Session(gate,sim.gc.classify)
    fresh=sim.gc.Dispatch('restart-'+journal.stem.replace('_','-'),':memory:')
    records=[]
    try:
        for t in range(0,30001,200):
            need(not gate.observe(t,0,'replayed-result','normal'),'normal cleared a latch')
            kw=dict(visible=True,healthy=True,clearance_confirmed=True,connected=True,
                    done=True,error_m=0.,error_deg=0.)
            bridge.feedback(fresh,t,kw)
            result=fresh.tick(t,True,**kw)
            records.append(dict(ms=t,status=result['status'],reason=result['reason'],granted=int(result['permit']),
                         complete=int(result['complete']),effects=','.join(result['effects'])))
            need(result['status']=='REVIEW' and not result['permit'] and not result['complete']
                 and {'STOP','ALERT'}<=set(result['effects']),'restart bypassed review')
    finally:
        fresh.close()
    need(digest(journal)==start,'unresolved journal changed')
    return records


def one(args):
    out,archive,result,old_entry=args
    group=result['group']
    name=result['name']
    key=dict(group=group,name=name,scene=name.split('_')[0],model=name.split('_')[1])
    parent=out/group
    path=parent/name
    before=archive/'main'/name
    journal=parent/(name+'.jsonl')
    need(digest(journal)==result['journal'],'journal hash')
    for src,meta in ((path,result),(before,old_entry)):
        need(digest(src/'trace.npz')==meta['npz'] and digest(src/'review.json')==meta['decision'],'raw hash')
    d=read(path/'review.json')
    old=read(before/'review.json')
    need(d['tasks']==old['tasks'] and not d['hit'] and not d['issue'] and old['reason']=='complete','context')
    checks=d['checks']
    items=[]
    original=old['checks']
    need(len(original)==3 and checks,'original scope')
    target=next((i for i,h in enumerate(original,1) if h['expected']=='alarm'),None)
    if group=='covered':target=COVERS[key['scene']]
    need(len(checks)==(target or 3),'missed inspection')
    records=[json.loads(line) for line in journal.read_text().splitlines()]
    need(records[0]=={'kind':'started','version':1},'session start')
    images=[]
    replies=d['replies']
    need(old['replies'][:len(replies)]==replies and all(r['accepted'] for r in replies),'changed accepted prefix')
    for i,(p,h) in enumerate(zip(checks,original),1):
        same_fields=('ms','expected','station','action_id')
        need(all(p[x]==h[x] for x in same_fields),'changed clock or task')
        picture=path/f'station{i}.png'
        image_sha=digest(picture)
        prior_sha=digest(before/picture.name)
        masked=group=='covered' and target==i
        need((image_sha!=prior_sha)==masked,'wrong visual difference')
        with Image.open(picture) as image:
            predicted=sim.gc.classify(image)
            need(np.array_equal(np.array(image),np.asarray(sim.gc.panel(p['expected'],
                1000+int(key['scene'][1:])*7+i-1,cover=masked))),'synthetic exposure')
        need(predicted==p['predicted']==('unknown' if masked else p['expected']),'classification mismatch')
        steps=[r for r in old['replies'] if r['id']==p['action_id']]
        need(len(steps)==1 and steps[0]['accepted'],'old was not accepted')
        idx=steps[0]['index']
        ack=[r for r in replies if r['id']==p['action_id']]
        need(len(ack)==int(predicted=='normal'),'incorrect receipt')
        journal_rows=[r for r in records if r.get('action')==p['action_id']]
        need([r['kind'] for r in journal_rows]==(['normal','consumed'] if ack else ['review']),'event order')
        need(journal_rows[0]['ms']==p['ms'] and all(r['step']==idx for r in journal_rows),'event mismatch')
        if ack:need(journal_rows[1]['ms']==ack[0]['ms'],'consumption')
        items.append(dict(**key,station=i,step=idx+1,ms=p['ms'],truth=p['expected'],covered=int(masked),
            classified=predicted,prior_ack_ms=steps[0]['ms'],new_ack_ms=ack[0]['ms'] if ack else None,
            accepted=int(bool(ack)),action=p['action_id'],sha=image_sha,prior_sha=prior_sha))
        images.append(image_sha)
    t=checks[-1]['ms']
    i=t//20
    with np.load(path/'trace.npz',allow_pickle=False) as a,np.load(before/'trace.npz',allow_pickle=False) as b:
        n=len(a['plant'])
        upto=i if target else n
        need(np.array_equal(a['warm'],b['warm']),'warm difference')
        for k in ('plant','mit','command','requested','observations'):
            need(np.array_equal(a[k][:upto],b[k][:upto]),'causal prefix mismatch '+k)
        q=np.vstack((a['warm'][-1,:13],a['plant'][:,:13]))
        need(n*20==d['events'][-1]['ms'],'wrong final state')
        for h in checks:need(stopped(q,h['ms']//20,h['ms']//20),'inspection in motion')
        peak=float(np.hypot(q[i:,7],q[i:,8]).max()*1000.) if target else None
        drift=float(np.max(np.linalg.norm(q[i:,:2]-q[i,:2],axis=1))*1000.) if target else None
        spin=float(np.max(abs(q[i:,12]))) if target else None
        review=bool(target)
        if review:
            why='panel_unreadable' if group=='covered' else 'panel_alarm'
            need(result['why']==d['reason']==why and d['fault']==why,'fault reason')
            need(holds(d['events'],t,idx),'not durably in review')
            need(not any(e['ms']>=t for e in replies),'late receipt')
            need(not any(e[1]>=t for e in d['restarts']),'late resume')
            need(stopped(q,i,n),'motion during review')
            ob=a['observations'][i:]
            need(np.all(ob[:,17]==0) and np.all(ob[:,18]==1) and np.all(ob[:,1]==idx),'late command permit')
            need(not a['requested'][i:].any() and not a['command'][i:].any(),'nonzero motion demand')
            need(not any(e['complete'] for e in d['events']),'unexpected completion')
        else:
            need(d['reason']=='complete' and d['events'][-1]['complete'] and len(replies)==len(d['tasks'])
                 and len(b['plant'])==n and stopped(q,n,n),'normal run blocked')
    probes=[dict(**key,**r) for r in challenge(journal,why)] if review else []
    return dict(**key,panel=len(items),status=d['reason'],station=target,prior_total=len(old['replies']),
                accepted=len(replies),pending=len(d['tasks'])-len(replies),review=int(review),
                decision_ms=t if review else None,review_ms=n*20-t if review else None,
                gate_delay_ms=0 if review else None,peak_mm_s=peak,peak_rad_s=spin,drift_mm=drift,
                prefix_ms=upto*20,restart_ticks=len(probes),original_trace=old_entry['npz'],
                trace=result['npz'],journal=result['journal']),items,probes


def run(out,prior,mode):
    old={r['name']:r for r in read(prior/'main/results.json')}
    known={str(Path(name)):h for h,name in (line.split(maxsplit=1) for line in
             (prior/'SHA256SUMS').read_text().splitlines())}
    need(known['main/results.json']==digest(prior/'main/results.json'),'reference seal')
    for r in old.values():
        for j in range(1,4):
            key='main/'+r['name']+'/station'+str(j)+'.png'
            need(known[key]==digest(prior/key),'reference image')
    results=read(out/'results.json')
    need(len(results)==len({(r['name'],r['group']) for r in results})==20,'scope')
    jobs=[(out,prior,r,old[r['name']]) for r in results]
    with ProcessPoolExecutor(max_workers=5) as pool:
        data=list(pool.map(one,jobs))
    for name,values in [('逐次.csv',[r for r,_,_ in data]),('逐站.csv',[v for _,items,_ in data for v in items]),
                         ('重启挑战.csv',[p for _,_,trials in data for p in trials])]:
        if mode=='write':
            with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
        elif mode=='verify':
            with (out/name).open(encoding='utf-8-sig',newline='') as f:
                expected=[{k:'' if v is None else str(v) for k,v in r.items()} for r in values]
                need(list(csv.DictReader(f))==expected,'changed '+name)
        else:raise ValueError('mode')
        print(mode,name,len(values))


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
