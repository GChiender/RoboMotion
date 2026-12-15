"""Compare complete routes, never combining isolated fixes into one result."""
import sys
import numpy as np
from pathlib import Path
from . import batch,store
from .batch import csv_out,m,read,require
from s2r_frontier.transfer_score import angles
GROUPS=[('提前核验','提前修正'),('停车核验','停车补偿'),('限时核验','限时补偿'),('双核验','双地面'),('补核验','补测')]

def routes(o,root):
    for v in batch.base(o).values():
        r=v['record']
        f=v['trace']
        check=angles(f.parent)
        yield dict(site=v['site'],model=v['model'],surface='DW',timing='D',variant='baseline',run=0,change='none',
            min_deg=min((i[1] for i in check),default=None),min_mm=min((i[2] for i in check),default=None),
            source=str(f.relative_to(o)),**{k:r[k] for k in ['strict','reason','steps','tasks','signed','end_ms','home_mm','trace']})
    for report,raw in GROUPS:
        for r in read(root/report/'任务.csv'):
            path=Path(r['source'])
            require(not path.is_absolute() and '..' not in path.parts,'path')
            base=root/raw if r['run']=='1' else o
            require(m.sha(base/path)==r['trace'],'digest')
            r.setdefault('surface','DW')
            r.setdefault('timing','D')
            if base!=o:r['source']=str(store.ROOT/raw/path)
            yield r

def run(o,root,out):
    data=list(routes(o,root))
    keys=['site','model','surface','timing','variant']
    table={}
    for r in data:
        key=tuple(r[k] for k in keys)
        require(key not in table,'repeated run')
        table[key]=r
    require(len(data)==849 and len(set(r['site'] for r in data))==168,'inventory')
    items=[]
    for key,r in sorted(table.items()):
        k=key[:-1]+('baseline',)
        base=table[k] if key[3]=='D' else {'strict':'1','trace':r['reference']}
        if 'reference' in r:require(r['reference']==base['trace'],'pair')
        old=int(base['strict']);new=int(r['strict'])
        items.append(dict(**{name:r[name] for name in keys},prior=old,recovered=int(old<new),lost=int(old>new),
            **{name:r[name] for name in 'strict reason steps tasks signed end_ms home_mm min_deg min_mm run change trace source'.split()}))
    groups=[]
    for series,model,surf,time in [('P','sr9','DW','D'),('F','sr9','DW','D'),('F','fit1','DW','D'),
                                     ('K','sr9','W','D'),('K','sr9','DW','D'),('P','sr9','DW','C')]:
        for name in ['baseline','predict','hold','pulse']:
            part=[r for r in items if r['site'].startswith(series) and (r['model'],r['surface'],r['timing'],r['variant'])==(model,surf,time,name)]
            if not part:continue
            groups.append(dict(series=series,model=model,surface=surf,timing=time,variant=name,n=len(part),
                **{k:sum(int(r[k]) for r in part) for k in ['run','strict','recovered','lost','steps','tasks','signed']},
                interventions=sum(r['change']!='none' for r in part),worst_deg=min(float(r['min_deg']) for r in part if r['min_deg'] not in (None,'')),
                failures=' '.join(r['site'] for r in part if not int(r['strict']))))
    require(len(groups)==21 and sum(r['run'] for r in groups)==300,'totals')
    out.mkdir()
    for name,payload in [('完整记录',items),('分组',groups),('变化与中止',[r for r in items if r['lost'] or r['recovered'] or not int(r['strict'])])]:
        csv_out(out/(name+'.csv'),payload)
    print(len(items),len({r['trace'] for r in items}),len(groups),'comparisons, distinct trace digests, groups')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
