"""Do not import the simulation or its scorer. Regenerate metrics from traces."""
from pathlib import Path
import csv,hashlib,json,itertools,sys
import numpy as np
if not __debug__:raise RuntimeError('enable assertions')
out=Path(__file__).resolve().parent
root=out.parent/'brake/loss'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
design=read(root/'设计.json')
assert design['code']==sha(root.parent/'fault.py') and design['plan']==sha(root.parent/'fault.md')
with (root/'故障.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
print('python',sys.version.split()[0],'numpy',np.__version__,'csv',sha(root/'故障.csv'))
def key(r):return r['id'],r['model'],r['mode'],r['brake']
lookup={key(r):r for r in rows}
ids={r['id'] for r in rows}
assert len(ids)==60 and len(lookup)==len(rows)==480==design['cases']
assert set(map(tuple,design['matrix']))==set(itertools.product(ids,['sr9','fit1'],['gpt','pair_loss']))
assert len(list(root.glob('*/*/trace.npz')))==480
def one(row):
    site,model,mode,brake=key(row)
    assert row['file']==f'{site}_{model}_flat_{mode}'
    f=root/brake/row['file'];p=f/'trace.npz';j=f/'review.json'
    assert sha(p)==row['sha'] and sha(j)==row['review']
    log=read(j)
    assert log['mode']==mode and log['model']==model and log['name']==row['file']
    with np.load(p) as data:
        z={k:data[k] for k in ('warm','plant','observations','columns','torques','requested','command','pairs','mit')}
    q=np.r_[z['warm'][-1:],z['plant'][:,:13]]
    ob=dict(zip(z['columns'],z['observations'].T))
    assert len(q)==len(ob['ms'])+1 and np.array_equal(ob['ms'],np.arange(len(q)-1)*20)
    assert np.isfinite(q).all()
    ref=log['start']+320
    pairs=z['pairs'];missing=pairs[pairs[:,5]==0]
    camera=mode=='pair_loss'
    if camera:
        assert len(missing)==1 and missing[0,2]==ref-4 and missing[0,1]==1
        assert missing[0,0]*20-80==ref
        assert ob['connected'].all()
    else:
        assert not len(missing)
        assert np.array_equal(ob['connected'],ob['ms']-ref<=200)
    fault='pair_missing' if camera else 'expired'
    assert row['reason']==row['fault']==log['fault']==log['reason']==fault
    detect=ref+(80 if camera else 220)
    assert np.array_equal(ob['trip'],ob['ms']>=detect)
    k=ref//20;i=detect//20
    assert not ob['permitted'][i:].any() and not z['requested'][i:].any()
    assert ob['permitted'][k:i].all() and z['requested'][k:i].any(axis=1).all()
    assert not log['restarts'] and not log['issue'] and not log['hit']
    post=[e for e in log['events'] if e['ms']>=detect]
    assert post[0]['ms']==detect and not any(e['permit'] for e in post)
    assert all(e['status']=='REVIEW' and e['local_fault']==fault for e in post)
    zero=(abs(z['command'][i:])<1e-10).all(1)
    first=int(np.flatnonzero(zero)[0])
    assert zero[first:].all()
    v=np.sqrt((q[:,7:9]**2).sum(1)); w=abs(q[:,12])
    low=(v<=.01)&(w<=.05)
    assert not low[i]
    points=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(low[i:],25).all(1))+24
    assert len(points) and points[-1]==len(q)-1-i
    confirmed=points[0]
    def extent(k):
        d=q[k:,:2]-q[k,:2]
        return float(np.sqrt((d*d).sum(1).max())*1000)
    torque=z['torques'][i:]
    values=dict(trigger_ms=log['start'],detected_ms=detect,lag_ms=detect-ref,withdrawn=1,zero_ms=first*20,
                settle_ms=confirmed*20,last_still=1,speed=v[i],spin=w[i],moving=1,peak=torque[:,0].max(),
                over=int(torque[:,2].sum()),extent_mm=extent(i),from_reference_mm=extent(k),
                observed_ms=20*(len(q)-1-i),hit=0)
    for key_,val in values.items():
        assert abs(float(row[key_])-val)<1e-9,(row['file'],key_,val,row[key_])
    if values['over']:print('over',row['file'],brake,values['peak'],torque[torque[:,2]>0])
    last_break=np.flatnonzero(~low[i:])[-1]
    final_confirmation=(last_break+25)*20
    assert final_confirmation<=values['observed_ms'] and final_confirmation>=values['settle_ms']
    extra=dict(final_confirmation=final_confirmation,final_pad=values['observed_ms']-final_confirmation,
          spin_peak_after=max(w[i+confirmed:]),npost=len(post),ticks=len(ob['ms'])-i,pending=int(ob['permitted'][k:i].sum()),
          still_broken=int(not low[i+confirmed:].all()),last_pad=(len(q)-1-i-confirmed)*20,
          first_low=int(np.flatnonzero(low[i:])[0])*20,final_peak=max(v[i+confirmed:]),
          first_missing_to_detect_ms=84 if camera else 200,from_missing_mm=extent(k+1) if not camera else '')
    return z,dict(file=row['file'],brake=brake,mode=mode,**values,**extra)
results=[]
for case in sorted(map(tuple,design['matrix'])):
    a,b=(lookup[case+(m,)] for m in ('fixed','ramp'))
    x,l=one(a);y,r=one(b)
    delta=y['mit']-x['mit']
    h=np.flatnonzero(delta.any((1,2)))[0]
    assert h*20==int(a['first_change_ms'])==int(b['first_change_ms'])==l['detected_ms']+l['zero_ms']
    assert (delta[h,-4:,4]==-4).all() and np.count_nonzero(delta[h])==4
    for field,n in [('warm',None),('plant',h),('observations',h+1),('command',h+1),('requested',h+1)]:
        assert np.array_equal(x[field][:n],y[field][:n])
    results.extend((l,r))
with (out/'audit.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
for mode in ('all','pair_loss','gpt'):
 for brake in ('all','fixed','ramp'):
    a=[v for v in results if mode in ('all',v['mode']) and brake in ('all',v['brake'])]
    def col(k):return np.array([v[k] for v in a])
    print(mode,brake,len(a),{k:int(sum(col(k))) for k in ('npost','ticks','pending','still_broken','over')})
    print({k:np.percentile(col(k),[0,50,100]).round(5).tolist() for k in ('first_low','settle_ms','extent_mm','from_reference_mm','peak','last_pad','final_confirmation','final_pad')})

broken=[r for r in results if r['still_broken']]
print('case ids',sorted(set(r['file'] for r in broken)))
print('broken peaks v and w',max(r['final_peak'] for r in broken),max(r['spin_peak_after'] for r in broken))
print('changed final count',sum(r['settle_ms']!=r['final_confirmation'] for r in results),
      'last tick only',sum(r['final_pad']==0 for r in results),
      'GPT peak since first missing heartbeat',max(r['from_missing_mm'] for r in results if r['mode']=='gpt'))
