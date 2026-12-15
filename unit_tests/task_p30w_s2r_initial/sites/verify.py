"""Read-only consistency check, comparing archived CSV data and the immutable simulation logs."""
from pathlib import Path
from collections import Counter
import csv,sys,json,hashlib
import numpy as np
from s2r_initial.sites_check import check
from s2r_initial.sites_run import offline

offline()
root=Path(sys.argv[1])
old=Path(sys.argv[2])
def read(p):
    with p.open() as f:return json.load(f)
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def summary(data):
    return dict(map_count=len(set(x['layout'] for x in data)),geometry=len(set(x['geometry'] for x in data)),
                uses=len(set(x['family'] for x in data)),finished=sum(x['reason']=='complete' for x in data),
                **{k:sum(int(x[k]) for x in data) for k in ('panels','ack','alarms')})
def limits(data,keys):
    for key in keys.split():
        a=[float(d[key]) for d in data]
        print(key,min(a),max(a))
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as fp:
        while b:=fp.read(1<<17):h.update(b)
    return h.hexdigest()

g=read(root/'main/design.json')['code']
for group in ['main','扩展/main']:
    prior=read(old/group/'design.json')['code']
    assert len(prior)==6
    assert all(g[k+'.py']==v for k,v in prior.items())
v=check(root)
for title,ns in v.items():
    expected=[{k:'' if val is None else str(val) for k,val in line.items()} for line in ns]
    assert expected==rows(root/(title+'.csv')),title
print('record replay', {k:len(r) for k,r in v.items()})
new=v['新增双模型']
prev=rows(old/'48图双模型.csv')
print('old',summary(prev))
print('new',summary(new))
print('aggregate',summary(prev+new))
assert len({(r['layout'],r['model']) for r in prev+new})==120
assert summary(prev+new)['geometry']==60
assert summary(prev+new)['uses']==30
assert len([r for r in new if r['detours']])==24
print('maps',len(read(root/'地图.json')),'obstacles',sum(len(r['boxes']) for r in read(root/'地图.json').values()))
print('total seconds',sum(r['duration_s'] for r in new),'total metres',sum(r['path_m'] for r in new))
limits(v['逐次'],'start_ms first_zero_ms stop_ms excursion_mm duration_ms onset_speed return_m bound_m')
limits(v['回执'],'m deg m_s rad_s')
limits(v['恢复'],'duration_ms since_exit_ms')
assert len({d['name'] for d in v['恢复']})==24 and all(d['clean']==1 and d['duration_ms']>=2000 for d in v['恢复'])
assert all(d['pass_window'] and d['accepted'] for d in v['回执'])
assert all(d['predicted']==d['expected'] and d['sha256']==digest(root/d['path']) for d in v['面板'])
alarm=0; post=0; total=0; cmds=0; intervals=0
for rec in new:
    path=root/rec['path']
    doc=read(path.parent/'review.json')
    ev=doc['events']
    replies={r['id']:r for r in doc['replies']}
    assert len(replies)==rec['tasks']
    assert all(r['accepted'] for r in replies.values())
    assert ev[-1]['complete'] and ev[-1]['action']['skill']=='return_home'
    assert not any(r['status']=='REVIEW' for r in ev)
    for item in doc['checks']:
        ticket=replies[item['action_id']]
        assert ticket['ms']>=item['ms']
        if item['expected']=='alarm':
            alarm+=1
            post+=any(r['ms']>ticket['ms'] and r['status']=='ACCEPTED' for r in ev)
    with np.load(path) as z:
        plant=z['plant']
        assert plant.shape[0]*20==ev[-1]['ms']
        total+=len(plant)
        cmds+=z['mit'].shape[0]
        intervals+=len(z['warm'])-1+len(plant)
        for i in np.flatnonzero(z['torques'][:,2]):
            print('clipped',rec['layout'],rec['model'],i*20,'ms to',i*20+20,z['torques'][i])
        for t in doc['replies']:
            r=plant[t['ms']//20-25:t['ms']//20]
            goal=doc['tasks'][t['index']][1]
            assert len(r)==25 and np.max(np.linalg.norm(r[:,:2]-goal,axis=1))<=.08
            assert np.max(np.linalg.norm(r[:,7:9],axis=1))<=.01 and np.max(abs(r[:,12]))<=.05
print('alarm continued',post,alarm)
assert post==alarm==18
print('state ticks',total,'MIT ticks',cmds,'segments',intervals)
print('OK')
