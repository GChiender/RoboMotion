"""Historical matched stops and post-run replay of the frozen candidate."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_reentry import brake_score as prior
from s2r_sweep.clock_review import table
from s2r_coast.proof import check
from .coast_data import archived,decode,describe,match
from .coast_run import inputs,require,write,load,sha


def historical(out):
    out.mkdir()
    inputs()
    rows=[];counts=[]
    for key,refs in archived().items():
        part,n=match(key,refs)
        rows.extend(part)
        counts.append(dict(site=key[0],kind=key[1],baseline=refs[0][1]['trace'],long=refs[1][1]['trace'],
                           base_total=n[0],base_unique=n[1],long_total=n[2],long_unique=n[3]))
    bands=describe(rows)
    table(out,'历史配对',counts)
    table(out,'历史停点',rows)
    table(out,'分层',bands)
    print('pairs',len(counts),'stops',len(rows))


def prefix(path,ref):
    """First different MIT frame is a leg-position edit with identical input history."""
    with np.load(path) as new,np.load(ref) as old:
        np.testing.assert_array_equal(new['warm'],old['warm'])
        u,v=new['mit'],old['mit']
        n=min(len(u),len(v))
        delta=np.flatnonzero((u[:n]!=v[:n]).any(axis=(1,2)))
        if not len(delta):
            require(sha(path)==sha(ref),'divergence without target edit')
            return -1
        i=int(delta[0])
        for name in ('observations','requested','command','plant','torques'):
            b=i+int(name in ('observations','requested','command'))
            require(np.array_equal(old[name][:b],new[name][:b]),'prefix '+name)
        d=u[i]-v[i]
        require(not d[12:].any() and not d[:12,1:].any() and not new['command'][i].any(),'first edit')
    return i*20


def candidate(root,d,rec,refs):
    mode=rec['mode']
    row,p,mon=prior.score(root/mode/'三维',d,rec['result'],mode)
    a,b=refs
    for k in prior.CLOCK+('provider','route_hash'):
        v='' if row[k] is None else str(row[k])
        require(v==a[1][k]==b[1][k],'clock '+k+' '+v+' '+a[1][k])
    check(p,True)
    info,changed,pick,ob,_=decode(p,row,rec['raw'],mode)
    t0,t1=[prefix(p,r[0]) for r in refs]
    require(t0==min(pick)*20 and t1==min((t*20 for t,l in pick.items() if l==6),default=-1),'choice')
    require(t0>=d['horizon'],'initial decision')
    with np.load(p) as z:
        cmd=z['command']; req=z['requested']
        require(not req[ob[:,17]==0].any(),'permission')
        prev=np.vstack((np.zeros((1,3)),cmd[:-1]))
        np.testing.assert_allclose(cmd,prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),atol=1e-12,rtol=0)
    row.update(raw=rec['raw'],vs_base_ms=t0,vs_long_ms=t1,edits=int(changed.sum()),
               blocked_edits=int(sum(changed&(ob[:,7]>0))),review_edits=int(changed[row['review_ms']//20:].sum()) if row['review_ms'] else 0,
               short_count=sum(l==6 for l in pick.values()),long_count=sum(l==12 for l in pick.values()))
    return row,p,mon,info,changed


def focus(d,row,p,mon,info,changed):
    site=row['site']
    with patch.dict(prior.FOCUS,{'U808':(29,[11.2,8.2])}):
        item=prior.focus(p,d['cfg']['maps'][site],row,mon,row['mode'],changed)
    if item['observed'] and item['step'] in info:
        hit=info[item['step']]
        require(hit['zero_ms']==item['zero_ms'] and abs(hit['d1400_deg']-item['change1400_deg'])<1e-8,'anchor')
        item.update(hit)
    return item


def common(previous,now,ms):
    """Contrast only the first handoff, for which both runs still have identical history."""
    a,=[i for i,x in previous.items() if x['zero_ms']==ms]
    x=previous[a];y=now[a]
    if not (ms==y['zero_ms'] and x['gz0']==y['gz0'] and x['selection']==12 and y['selection']==6):
        raise ValueError('different entry or treatment')
    delta={('delta_'+k):abs(y[k])-abs(x[k]) for k in ('d120_deg','d400_deg','tail_deg','d1400_deg')}
    return dict(step=a,zero_ms=ms,gz0=x['gz0'],**delta,
                **{'long_'+k:v for k,v in x.items()},**{'split_'+k:v for k,v in y.items()})


def audit(root,out):
    d,spec=inputs()
    records=load(root/'回执.json')
    require(spec==load(root/'设计.json') and len(records)==len(spec['jobs']),'receipt')
    refs=archived()
    seen=set()
    rows=[]; stops=[];pairs=[]
    for rec,(mode,j) in zip(records,spec['jobs']):
        require(rec['mode']==mode and rec['result']['job']==j,'job')
        key=tuple(j[2:4])
        if key not in seen:
            for p,row,h in refs[key]:
                info,changed,*_=decode(p,row,h,row['mode'])
                if row['mode']=='long':long_stops=info
                stops.append(focus(d,row,p,load(p.parent.parent/'monitor.json'),info,changed))
                rows.append(dict(row,raw=h))
            seen.add(key)
        case=candidate(root,d,rec,refs[key])
        if mode=='split':
            first=common(long_stops,case[3],case[0]['vs_long_ms'])
            pairs.append(dict(site=j[2],kind=j[3],**first))
        rows.append(case[0])
        stops.append(focus(d,*case))
        print(mode,key,case[0]['passed'],case[0]['reason'],flush=True)
    require(len(rows)==len(stops)==40,'matrix')
    table(out,'轨迹',rows)
    table(out,'关键停点',stops)
    stats={}
    for m in ('base','long','split','even'):
        r=[v for v in rows if v['mode']==m]
        stats[m]=dict(n=len(r),passed=sum(int(u['passed']) for u in r),
                      failures=[[u['site'],u['kind'],u['reason']] for u in r if not int(u['passed'])])
    write(out/'回执.json',dict(design=sha(root/'设计.json'),receipt=sha(root/'回执.json'),
        jobs=stats,device=False,tables={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))


    require(len(pairs)==12,'first contrast')
    table(out,'首个分歧',pairs)


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:3])
    historical(out)
    audit(root,out)
