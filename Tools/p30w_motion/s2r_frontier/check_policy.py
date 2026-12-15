"""Causality of as-recorded actions and paired baseline, no new simulation."""
from .terminal import *
from s2r_mission.branch import csv_out
from s2r_margin import compare

def verify(job):
    o,root,maps,model,margin,period,a,r=job
    s,v=a['site'],a['version']
    path=root/v/(s+'.npz')
    require(m.sha(path)==a['policy_log'],'decision log')
    receipt=m.load(root/v/ARM/'late'/(s+'_sr9_normal.json'))
    require(receipt==a['item'],'receipt')
    rows,steps,_,photos,_,_=audit.audit((o,root/v,maps,period,(s,'sr9',ARM),a['item']))
    row,=rows
    f=root/row['path']
    ref=o/SOURCE/r['path']
    require(m.sha(ref)==r['trace'],'baseline')
    report=m.load(f.with_name('review.json'))
    report['initial_xy']=maps[s]['start']
    with np.load(f) as z,np.load(path) as w,np.load(ref) as x:
        log=w['log'];dec=w['choices']
        with patch.object(c,'Terminal',gate.factory(margin) if v=='screen' else c.Terminal):
            calls,changes=policy.replay(z['observations'],z['requested'],report,log,dec,model)
        for y in dec:review.verify_arm(int(y[2]),v,bool(y[1]),y[13:18],margin)
        k=changes[0] if changes else None
        require(np.array_equal(z['warm'],x['warm']),'reset')
        if k is None:require(row['trace']==r['trace'],'no action but changed')
        else:
            for key in ('requested','command','observations','plant','torques','mit'):
                n=k+int(key=='observations')
                require(np.array_equal(x[key][:n],z[key][:n]),'unpaired '+key)
            require(not np.array_equal(x['requested'][k],z['requested'][k]),'no change')
        details=[dict(version=v,site=s,tick=int(t),step=int(z['observations'][int(t),1])+1,
            eligible=int(valid),action=int(action),max_gain=max(values[-5:])) for t,valid,action,*values in calls]
        result=dict(site=s,version=v,initial=int(r['strict']),reference=r['trace'],trace=row['trace'],path=row['path'],
            first_ms=20*k if k is not None else None,choices=len(calls),altered=len(changes),
            **{q:row[q] for q in ('steps','tasks','strict','signed','reason','end_ms','clearance_m','home_mm')})
        return result,details

def run_check(o,root,out,n):
    maps,model,plan=design(o)
    require(plan==m.load(root/'冻结.json'),'frozen inputs')
    previous={r['site']:r for r in read(o/SOURCE/'新图核验/任务.csv') if r['model']=='sr9' and r['method']==ARM}
    items=m.load(root/'完成.json')
    require([[r['site'],r['version']] for r in items]==plan['jobs'],'grid')
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(verify,[(o,root,maps,model,plan['margin'],plan['noise'],a,previous[a['site']]) for a in items]))
    out.mkdir()
    csv_out(out/'接近对照.csv',[a for a,b in data])
    csv_out(out/'接近选择.csv',[r for a,b in data for r in b])
    for k in ('prior','screen'):
        rows=[a for a,b in data if a['version']==k]
        print(k,'n',len(rows),'passed',sum(r['strict'] for r in rows),'failed',[r['site'] for r in rows if not r['strict']],
              'changed',sum(bool(r['altered']) for r in rows),'choices',sum(r['choices'] for r in rows))

if __name__=='__main__':run_check(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
