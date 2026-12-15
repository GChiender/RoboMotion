"""Post-selection diagnostics. A feedback field is an observable, not a torque transducer."""
from collections import defaultdict,Counter
from statistics import median,mean
import json,sys
from pathlib import Path
from .segment import real,require,output,MS,sha
from .context import HERE

def event(r):return r['clip'],r['axis'],r['event_ns']

def align(events,meters):
    index={event(m):m for m in meters}
    keys={(event(r),r['lag']) for r in events}
    require(len(index)==len(meters) and len(keys)==len(events) and keys=={(k,d) for k in index for d in ('0','4')},'unmatched')
    for r in events:
        m=index[event(r)]
        require(m['dq16_ns']==r['real_ns'],'wheel/time mismatch')
        seen=m['status']=='seen'
        edge=int(m['first_ns']) if seen else None
        own=int(r['direct_ns']) if r['direct_ns'] else None
        measured=int(r['real_ns']) if r['real_ns'] else None
        include=seen and own is not None
        prior=bool(seen and measured is not None and measured<edge)
        yield dict(session=m['session'],clip=m['clip'],axis=r['axis'],event_ns=r['event_ns'],lag=r['lag'],
            field_ns=edge,field_confirmed=int(m['two_levels']),host_gap=m['host_gap'],measured_ns=measured,
            early_measured=int(prior),actual_change_ns=own,applied_ns=r['applied_ns'],tag=r['tag'],
            relative_ms=(own-edge)/MS if include else None,applied_before_field=int(int(r['applied_ns'])<=edge) if include else None)

def scores(rows):
    blocks=defaultdict(list)
    for row in rows:
        for axis in [row['axis'],'all']:
            blocks[row['session'],row['lag'],axis].append(row)
    out=[]
    for (session,lag,j),values in blocks.items():
        ok=[r for r in values if r['relative_ms'] is not None]
        exact=[r for r in ok if r['field_confirmed'] and not int(r['host_gap'])]
        def middle(key):return median(v[key]/MS for v in ok)
        out.append(dict(session=session,lag=lag,axis=j,events=len(values),both=len(ok),
            field_p50_ms=middle('field_ns'),direct_p50_ms=middle('actual_change_ns'),
            signed_p50_ms=median(v['relative_ms'] for v in ok),
            field_mae_ms=mean(abs(v['relative_ms']) for v in ok),
            strict=len(exact),strict_mae_ms=mean(abs(r['relative_ms']) for r in exact) if exact else None,
            ahead=sum(r['early_measured'] for r in ok),before_field=sum(v['applied_before_field'] for v in ok),
            **{t:sum(v['tag']==t for v in values) for t in ('before','prior','missing','unresolved','consistent')}))
    return out

def trajectory(root):
    windows=real.load_rows(root/'分离/波形.csv')
    free=real.load_rows(root/'整段/自由仿真.csv')
    optics=real.load_rows(root/'整段/双摄.csv')
    table=[]
    for role in ['fit','C_rest','D']:
        def which(r):
            k=r['clip']
            return 'D' if k.startswith('D') else 'fit' if k in ('左横移_003','左横移_005') else 'C_rest'
        for lag,tau in [('0','0'),('4','0'),('4','1')]:
            def select(data):
                return [r for r in data if which(r)==role and r['lag']==lag and r['tau']==tau and r.get('axis','all')=='all']
            rows=select(free)
            brief=select(windows)
            images=select(optics)
            require(len(brief)==len(rows)==len(set(r['clip'] for r in brief)),'trajectory coverage')
            def avg(c,k):return mean(float(r[k]) for r in c)
            metrics={k:avg(rows,k) for k in ('leg_rmse','wheel_rmse','gyro_rmse','tilt_rmse_deg','yaw_rmse_deg')}
            table.append(dict(group_id=role,lag=lag,tau=tau,clips=len(rows),wave=avg(brief,'rmse'),cold=avg(brief,'cold_rmse'),
                 **metrics,optical_count=sum(int(x['n']) for x in images),
                 optical_rmse=(sum(int(x['n'])*float(x['xyz_rmse'])**2 for x in images)/sum(int(x['n']) for x in images))**.5 if images else None))
    return table

def run(root,echo,dest):
    records=list(align(real.load_rows(root/'分离/单轮.csv'),real.load_rows(echo/'逐项.csv')))
    rows=scores(records)
    dest.mkdir(exist_ok=False)
    output(dest,'关联',records)
    output(dest,'时序',rows)
    output(dest,'转移',trajectory(root))
    print('MATCH',len(records),len(rows))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
