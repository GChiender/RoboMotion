from pathlib import Path
import sys,json,hashlib
import numpy as np
root=Path(sys.argv[1])
def read(p):return json.loads(p.read_text())
for key,d in read(root/'plan.json')['sources'].items():
 path=next(p for p in Path('Tools/p30w_motion').glob('*/'+key) if p.parent.name in ('patrol30','s2r_cycle'))
 assert hashlib.sha256(path.read_bytes()).hexdigest()==d
rows=read(root/'results.json')
assert len(rows)==len({(r['id'],r['case']) for r in rows})==72
for r in rows:
 key=r['id']+'_'+r['case']
 trace=read(root/(key+'.json'))
 assert trace['result']==r and r['passed'] and not r['fault']
 a=dict(np.load(root/(key+'.npz')))
 t=r['failed_at_ms']
 events=trace['events']
 tx=next(e['t'] for e in events if not e['ok'])
 assert tx==t+(200 if r['case']=='silent' else 0)
 assert t==next(e['t'] for e in events if e['absent'])
 q=a['plant'];d=a['request'];c=a['command'];n=len(c)
 assert q.shape==(n,45) and d.shape==c.shape==(n,3) and a['mit'].shape==(n,16,6)
 assert len(set(a['axis']))==16 and np.isfinite(q).all() and np.isfinite(a['mit']).all()
 assert np.all(d[tx//20:]==0.)
 assert np.all(c[(tx+r['slew_tail_ms'])//20:]==0.)
 np.testing.assert_allclose(c[1:],c[:-1]+np.clip(d[1:]-c[:-1],[-.02,-.02,-.04],[.02,.02,.04]))
 assert [v['t'] for v in events]==list(range(0,t+4001,200))
 speed=np.linalg.norm(q[:,7:9],axis=1)
 assert abs(r['initial_speed']-speed[t//20-1])<1e-12
 assert speed[t//20-1]>.135
 for edge,field in ((t,'peak_from_loss_m'),(tx,'peak_from_detect_m')):
    i=edge//20
    assert abs(r[field]-np.linalg.norm(q[i:,:2]-q[i-1,:2],axis=1).max())<1e-10
 for event in events:
    stamp=event['t']
    if stamp>=tx:
        i=stamp//20
        assert event['effects']==['STOP','ALERT'] and not event['permit'] and not event['ok']
        assert event['status']=='REVIEW'
        stop=speed[i-25:i].max()<=.01 and abs(q[i-25:i,12]).max()<=.05
        assert stop==event['stopped']==(stamp>=tx+r['stop_after_detect_ms'])
    if stamp>=t+800:assert event['heartbeat']==stamp and not event['ok']
 assert r['stop_after_loss_ms']<=2200
print('72 traces individually checked',sum(len(read(p)['events']) for p in root.glob('P*.json')),'ticks')
for kind in ('down','silent'):
 sel=[r for r in rows if r['case']==kind]
 assert len(sel)==36
 for k in ('initial_speed','peak_from_loss_m','peak_from_detect_m','stop_after_loss_ms','slew_tail_ms'):
    a,b=min(r[k] for r in sel),max(r[k] for r in sel)
    print(kind,k,a,b,[r['id'] for r in sel if r[k]==b][:4])
