"""Independently re-evaluate both observation paths, link each first intervention to the base."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,math
import numpy as np
from . import transfer as tr,audit
from .terminal import gate,c,review,policy,read,csv_out,m,require,ARM,SOURCE,sim

def angles(folder):
    record=m.load(folder/'review.json')
    vals=[]
    for item in record['geometry']:
        r=item['result']
        limit=5-r['error_deg']-r['yaw_pad_deg']
        mm=80-1000*(r['error_m']+r['position_pad_m'])
        require((limit>=0 and mm>=0)==r['allow'],'acceptance changed')
        vals.append((item['ms'],limit,mm,r['error_deg']))
    return vals

def verify(job):
    o,root,maps,model,margin,noise,r,b=job
    s=r['site'];d=r['model']
    rec=m.load(root/ARM/'late'/f'{s}_{d}_normal.json')
    require(r['item']==rec and m.sha(root/(s+'.npz'))==r['policy_log'],'trial')
    rows,acks,resets,photos,holds,times=audit.audit((o,root,maps,noise,(s,d,ARM),rec))
    row,=rows
    f=root.parent/row['path']
    ref=o/b['source']
    require(m.sha(ref)==b['trace'] and m.sha(f)==row['trace'],'trace')
    return check_result(f,ref,maps,model,margin,root/(s+'.npz'),row,b,'screen')

def check_result(f,ref,maps,model,margin,actions,row,b,version):
    s=row['site'];d=row['model']
    timeline=m.load(f.with_name('review.json'))
    timeline['initial_xy']=maps[s]['start']
    reports=angles(f.parent)
    with np.load(f) as z,np.load(ref) as a,np.load(actions) as w:
        log=w['log'];choices=w['choices']
        with patch.object(c,'Terminal',gate.factory(margin)):
            calls,changes=policy.replay(z['observations'],z['requested'],timeline,log,choices,model)
        require(len(choices)==len(calls) and len(z['plant'])==row['end_ms']//20,'clocks')
        for v in choices:review.verify_arm(int(v[2]),version,bool(v[1]),v[13:18],margin)
        q=min(len(a['plant']),len(z['plant']))
        req=np.flatnonzero((z['requested'][:q]!=a['requested'][:q]).any(1))
        diff=np.flatnonzero((z['mit'][:q]!=a['mit'][:q]).any((1,2)))
        k=min(req[0] if len(req) else q,diff[0] if len(diff) else q)
        require(np.array_equal(a['warm'],z['warm']),'warmup')
        for name in ('requested','command','observations','mit','plant','torques'):
            n=k+int(name=='observations' and k<q)
            require(np.array_equal(a[name][:n],z[name][:n]),'different prefix '+name)
        first='none'
        if k==q:
            require(row['trace']==b['trace'] and not changes,'unexplained trajectory')
        elif len(req) and req[0]==k:
            require(changes and changes[0]==k,'unregistered change')
            first='approach'
        else:
            delta=z['mit'][k]-a['mit'][k]
            require(not delta[:12].any() and not delta[-4:,[0,1,3,4,5]].any() and
                    abs(z['command'][k]).max()<=1.e-10 and row['applied_ms']==k*20,'hold')
            first='hold'
    summary=dict(site=s,model=d,version=version,base_ok=int(b['strict']),reference=b['trace'],trace=row['trace'],
        source=row['path'],first_change=first,shared_ticks=int(k),choices=len(calls),selected=int(sum(x[2]!=0 for x in calls)),
        changed_ticks=len(changes),hold_ticks=row['active'],first_hold_ms=row['applied_ms'],
        angle_left_deg=min((v[1] for v in reports),default=None),position_left_mm=min((v[2] for v in reports),default=None),
        **{k:row[k] for k in ('strict','reason','steps','tasks','signed','end_ms','clearance_m','home_mm','residual_ms')})
    decisions=[dict(site=s,model=d,tick=int(t),eligible=int(ok),action=int(arm),gain=max(feature[-5:]))
               for t,ok,arm,*feature in calls]
    return summary,decisions

def run(o,root,out,n):
    maps,model,spec=tr.setup(o)
    data=m.load(root/'完成.json')
    require(spec==m.load(root/'冻结.json') and spec['jobs']==[[a['site'],a['model']] for a in data],'schedule')
    require(m.load(root/'sync100/late/45/normal/normal/bounded/地图.json')==maps,'geometry')
    baseline={r['site']:r for r in read(o/'视觉/停靠裕量01/对照/全组.csv') if r['model']=='sr9' and r['method']=='base'}
    for r in read(o/SOURCE/'新图核验/任务.csv'):
        if r['method']=='base' and r['model']=='fit1':baseline[r['site']]=dict(r,source=str(SOURCE/r['path']))
    require(set(baseline)==set(maps),'reference set')
    with ProcessPoolExecutor(n) as pool:
        vals=list(pool.map(verify,[(o,root,maps,model,spec['margin'],spec['noise'],r,baseline[r['site']]) for r in data]))
    out.mkdir()
    csv_out(out/'迁移.csv',[a for a,b in vals]);csv_out(out/'选择.csv',[x for a,b in vals for x in b])
    for modelname in ['sr9','fit1']:
        rows=[a for a,b in vals if a['model']==modelname]
        print(modelname,len(rows),sum(a['base_ok'] for a in rows),'->',sum(a['strict'] for a in rows),
           'lost',[a['site'] for a in rows if a['base_ok'] and not a['strict']],
           'failed',[a['site'] for a in rows if not a['strict']], 'prefixes',sum(a['shared_ticks'] for a in rows))

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
