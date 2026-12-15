"""Camera-age budget at 50 Hz. No assumption of simultaneous execution of two GPU paths."""
from collections import defaultdict
import sys, csv, math, json
from pathlib import Path
import numpy as np
from .inputs import MS, describe, sha, jsonl, require, write


def completions(rx, costs):
    result=[]
    last=-1
    end=0
    for start,cost in zip(rx,costs,strict=True):
        require(start>=last and math.isfinite(cost) and cost>=0,'invalid input')
        end=max(start,end)+math.ceil(cost*MS)
        result.append(end)
        last=start
    return result


def trace(stamps,ready,start,end,phase):
    require(len(stamps)==len(ready)>0 and 0<=phase<20 and ready[0]<=start<end,'bad window')
    require(all(x<=y for x,y in zip(ready,ready[1:])),'queue order')
    ticks=np.arange(start+phase*MS,end,20*MS,dtype=np.int64)
    idx=np.searchsorted(ready,ticks,side='right')-1
    age=(ticks-np.asarray(stamps)[idx])/MS
    require((age>=0).all(),'future timestamp')
    return ticks,age


def longest(good):
    edges=np.diff(np.r_[0,good,0].astype(int))
    return int(np.max(np.where(edges==-1)[0]-np.where(edges==1)[0],initial=0))


def match(row,group):
    cost=None
    require(len(group)==len(row['views']) and {f['camera'] for f in group}==set(row['views']),'camera count')
    for f in group:
        v=row['views'][f['camera']]
        require(f['batch']==row['batch'] and f['size']==len(group)
                and all(v[k]==f[k] for k in ('segment','idx','sequence','sha256'))
                and v['alarm']==f['v10_alarm'],'wrong reference')
        curr=(f['pair_ms'],f['decode_ms'])
        require((cost is None or cost==curr) and min(curr)>=0,'cost')
        cost=curr
    return sum(cost)


def fetch(root,name):
    path=root/('时序_'+name)/'timeline.jsonl'
    alias='fresh' if name=='current' else name
    quick=root/'快路对照'/(alias+'.jsonl')
    require(sha(quick)==json.loads((quick.parent/'run.json').read_text())['outputs'][alias]
        and sha(path)==json.loads((path.parent/'timing.json').read_text())['timeline_sha256'],'source')
    rows=jsonl(path)
    groups=defaultdict(list)
    for f in jsonl(quick):groups[f['batch']].append(f)
    require(list(groups)==[r['batch'] for r in rows],'batch sequence')
    costs=[match(r,groups[r['batch']]) for r in rows]
    return rows,groups,costs


def old_event(root):
    rows,by_id,costs=fetch(root,'old')
    indices=[i for i,r in enumerate(rows) if (v:=r['views'].get('video2'))
             and v['segment']==220 and 365<=v['idx']<=480]
    require(len(indices)==116 and len({rows[i]['window'] for i in indices})==1,'wrong clip')
    end=0
    boot=None
    quick={}
    for r,ms in zip(rows,costs,strict=True):
        if boot!=r['boot']:end=0
        boot=r['boot']
        end=max(r['rx_ns'],end)+math.ceil(ms*MS)
        quick[r['batch']]=end
    result={}
    start=rows[indices[0]]['ready_ns']
    for name in ['V10','early']:
        for i in indices:
            r=rows[i]
            frames=r['views'].values() if name=='V10' else by_id[r['batch']]
            f=next((f for f in frames if f['near'] or f['uncertain']),None)
            if f is None:continue
            stamp=r['views'][f['camera']]['estimate_ns']
            ready=r['ready_ns'] if name=='V10' else quick[r['batch']]
            delta=ready-start
            result[name]=dict(camera=f['camera'],idx=f['idx'],batch=r['batch'],near=f['near'],
                    uncertain=f['uncertain'],since_first_v10_ms=delta/MS,frame_to_output_ms=(ready-stamp)/MS,
                    next_tick_ms=20*math.ceil(delta/(20*MS)))
            break
    return result


def run(root,dest):
    rows,_,costs=fetch(root,'current')
    require(len(rows)==576 and all(r['ref'] and r['pair'] and r['sync_ns']<=10*MS and
            r['window']==0 for r in rows),'not one clean input stream')
    rx=[r['rx_ns'] for r in rows]
    stamps=[min(v['estimate_ns'] for v in r['views'].values()) for r in rows]
    paths={'V10':[r['ready_ns'] for r in rows],'early':completions(rx,costs)}
    for n in [0,5,10,20,40,80]:
        paths['fixed_'+str(n)]=completions(rx,[n]*len(rx))
    start=max(p[0] for p in paths.values())
    end=rx[-1]
    stats=dict(window_ms=(end-start)/MS,event=old_event(root),paths={})
    table=[]
    for name,p in paths.items():
        at_output=[(a-b)/MS for a,b in zip(p,stamps,strict=True)]
        all_ages=[]
        for phase in range(20):
            ts,age=trace(stamps,p,start,end,phase)
            good=age<=250
            all_ages.extend(age)
            table.append(dict(path=name,phase_ms=phase,ticks=len(ts),over_250=int((~good).sum()),
                first_stale_ms=float((ts[~good][0]-start)/MS) if not good.all() else None,
                longest_fresh_ticks=longest(good),p95_ms=float(np.percentile(age,95)),max_ms=float(max(age))))
        stats['paths'][name]=dict(output=describe(at_output),at_use=describe(all_ages),
            use_under_budget_pct=100*float(np.mean(np.array(all_ages)<=250)),
            max_fresh_ticks=max(x['longest_fresh_ticks'] for x in table[-20:]),
            continuous_phases=sum(x['over_250']==0 for x in table[-20:]),
            spent_before_next_ms=max((later-earlier)/MS for later,earlier in zip(p[1:],stamps)))
    dest.mkdir()
    write(dest/'budget.json',stats)
    with (dest/'逐相位.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(stats['event'])
    for name,m in stats['paths'].items():
        print(name,*[round(v,3) for v in (m['output']['p95'],m['at_use']['p95'],
            m['at_use']['worst'],m['use_under_budget_pct'],m['max_fresh_ticks'],m['continuous_phases'],m['spent_before_next_ms'])])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
