"""P11. Same deterministic screen + 100 ms correction, independent finite camera cost tape."""
import json,sys
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from s2r_frontier import transfer as tx,transfer_score as ts,audit
from s2r_async import route,assess
from s2r_rgb.inputs import write,jsonl,require
from .long_source import VISION,MS,SIZE,digest
from .long_times import release_rows

O=VISION.parent
CAM=VISION/'本台图像时序01'
BASE=VISION/'接近串联01'
SITE='P11'
MODEL='sr9'
REFERENCE='0ad9ee9a2c78f16c0b9b978a71eb70e54710c358274c01b31991e026e83ba411'
OLD=5301
VERSIONS=('D','C_short','C')
def admission(captures,rows):
    """The async simulator trips immediately on finite trace exhaustion; only missing sentinels may follow."""
    prev=-10**15
    used=0
    require(bool(rows) and len(captures)>0,'empty camera series')
    for i,(idx,t,stamp,ready,a,b,copies) in enumerate(captures):
        require(idx==i and t==100*i-600,'serial or time')
        if i+1>=len(rows):
            require((stamp,ready,copies)==(-1,0,0),'fabricated suffix')
            continue
        r=rows[i+1]
        service=r['ready_ns']-r['received_ns']
        require(service>0 and stamp==(t-4)*MS and copies==1,'exposure')
        end=max(stamp+30*MS,prev)+(service*80+99)//100
        require(end==ready,'FIFO')
        prev=end;used+=1
    return used

def first(a,b):
    n=min(len(a),len(b))
    mismatch=np.flatnonzero(np.any((a[:n]!=b[:n]).reshape(n,-1),axis=1))
    k=int(mismatch[0]) if len(mismatch) else n
    require(np.array_equal(a[:k],b[:k]),'prefix')
    return dict(shared=k,first_ms=20*k if k<n else None,paired=n)

def compare(ref,new):
    with np.load(ref) as a,np.load(new) as b:
        require(np.array_equal(a['warm'],b['warm']) and np.array_equal(a['columns'],b['columns'])
             and np.array_equal(a['axis'],b['axis']),'initial state or axes')
        changes={k:first(a[k],b[k]) for k in ('plant','requested','command','observations','mit','torques')}
        x,y=a['observations'],b['observations']
        for indices,key in (([15,16],'camera_clock'),([11,12,13,14,17,18,19],'permit_signals'),
                            ([i for i in range(20) if i not in (15,16)],'obs_except_serial_age')):
            changes[key]=first(x[:,indices],y[:,indices])
        changes['permitted']=first(x[:,17],y[:,17])
        changes['policy_prefix_ticks']=min(changes[k]['shared'] for k in
            ('plant','requested','command','mit','torques','permitted'))
        return changes

def reference():
    ref,=[v for v in ts.read(BASE/'迁移核验/迁移.csv') if v['site']==SITE and v['model']==MODEL]
    path=BASE/ref['source']
    require(digest(path)==ref['trace']==REFERENCE and ref['reason']=='trace_end'
          and (int(ref['steps']),int(ref['tasks']),int(ref['signed']),int(ref['end_ms']))==(39,45,3,530800),'baseline')
    return path

def load(folder,version):
    require(version in VERSIONS,'experiment')
    if version=='D':
        rows=route.original(CAM)
        require(len(rows)==OLD,'D tape length')
        return rows
    raw=folder/'delivery'
    info=json.loads((raw/'summary.json').read_text())
    require(digest(raw/'full.jsonl')==info['rows'] and digest(folder/'replay/gpu.jsonl')==info['gpu']
        and digest(folder/'clock/timing.json')==info['timing'],'source hashes')
    rows=jsonl(raw/'full.jsonl')
    require(len(rows)==SIZE and rows==release_rows(folder/'replay',folder/'clock'),'camera replay')
    return rows[:OLD] if version=='C_short' else rows

@contextmanager
def overlay(rows):
    def source(path):
        require(path==CAM,'unexpected path')
        return rows
    require(route.PROFILES['goal']==(30,80),'profile')
    # Patch only the two readers in this private offline process. Retain terminal trip, FIFO and all gates.
    with patch.object(route,'original',source),patch.object(assess,'original',source), \
            patch.object(assess,'costs',lru_cache(maxsize=1)(assess.costs.__wrapped__)):
        yield

def setup(folder,version):
    route.mission.offline()
    maps,model,plan=tx.setup(O)
    require(maps==tx.m.load(BASE/'screen/sync100/late/45/normal/normal/bounded/地图.json'),'map')
    require(tx.m.load(BASE/'screen/冻结.json')==plan,'frozen policy')
    rows=load(folder,version)
    root=folder/'runs'/version
    return root,rows,maps,model,plan

def proof(root,rows,maps,model,plan):
    item=tx.m.load(root/'record.json')
    require(item['item']==tx.m.load(root/'sync100/late/P11_sr9_normal.json') and digest(root/'P11.npz')==item['policy_log'],'item')
    record,acks,resets,photos,holds,moments=audit.audit((O,root,maps,plan['noise'],(SITE,MODEL,tx.ARM),item['item']))
    row,=record
    path=root.parent/row['path']
    require(digest(path)==row['trace'] and row['tasks']==45,'route identity')
    result=tx.m.load(path.parents[1]/'result.json')
    require(result['profile']=='goal' and result['surface']=='DW' and result['rule']=='ramp','fixture')
    timeline=tx.m.load(path.with_name('review.json'))
    timeline['initial_xy']=maps[SITE]['start']
    reports=ts.angles(path.parent)
    with np.load(path) as z,np.load(root/'P11.npz') as w:
        with patch.object(ts.c,'Terminal',tx.gate.factory(plan['margin'])):
            calls,changes=ts.policy.replay(z['observations'],z['requested'],timeline,w['log'],w['choices'],model)
        for v in w['choices']:ts.review.verify_arm(int(v[2]),'screen',bool(v[1]),v[13:18],plan['margin'])
        require(len(calls)==len(w['choices']) and len(z['plant'])*20==row['end_ms'],'controller clocks')
    with np.load(path.parents[1]/'async.npz') as a:
        cap=a['capture']
        count=admission(cap,rows)
        missing=len(cap)-count
        first_exhaust=int(cap[count,1]) if missing else None
        if missing and row['reason']=='trace_end':
            require(row['review_ms']==first_exhaust and (a['updates'][a['updates'][:,0]>=first_exhaust,7]==1).all(),
                'uncensored end')
    ref=reference()
    if root.name=='D':
        require(row['trace']==REFERENCE and count==OLD-1 and row['review_ms']==529400 and row['residual_ms']==320,
                'baseline reproduction')
    report=dict(version=root.name,row=row,issued=len(calls),changed_ticks=len(changes),
        compared_to_D=compare(ref,path),data_rows=len(rows),used_pairs_including_warmup=count,
        warm_pairs=6,skipped_first=1,unavailable_after_end=missing,trace_end_ms=first_exhaust,
        min_spare_deg=min((float(w[1]) for w in reports),default=None),
        min_spare_mm=min((float(w[2]) for w in reports),default=None))
    return report,[record,acks,resets,photos,holds,moments]

def run(folder,version,verify):
    root,rows,maps,model,plan=setup(folder,version)
    with overlay(rows):
        if not verify:
            root.mkdir(parents=True)
            tx.prepare(root,maps)
            item=tx.execute((O,root,model,plan['margin'],SITE,MODEL))
            write(root/'record.json',item)
        report,entries=proof(root,rows,maps,model,plan)
    if not verify:
        for name,table in zip(('任务','回执','恢复','点检','停车','时序'),entries,strict=True):
            if table:ts.csv_out(root/(name+'.csv'),table)
        with (root/'outcome.json').open('x') as f:json.dump(report,f,default=lambda t:t.item(),allow_nan=False,indent=2)
    else:
        require(json.loads(json.dumps(report,default=lambda t:t.item()))==tx.m.load(root/'outcome.json'),'outcome')
        import tempfile
        with tempfile.TemporaryDirectory(dir=folder) as td:
            for name,table in zip(('任务','回执','恢复','点检','停车','时序'),entries,strict=True):
                if not table:continue
                check=Path(td)/(name+'.csv');ts.csv_out(check,table)
                require(digest(check)==digest(root/check.name),'table')
    print(json.dumps(report,default=lambda t:t.item(),allow_nan=False))

if __name__=='__main__':
    require(sys.argv[1] in ('run','verify'),'mode')
    run(Path(sys.argv[2]),sys.argv[3],sys.argv[1]=='verify')
