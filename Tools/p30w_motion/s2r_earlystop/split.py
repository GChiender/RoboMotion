"""Run the locked split stop rule over the remaining standard jobs. Local only."""
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from . import coast_run as first
from .coast_run import brake,ex,load,write,sha,require

ROOT=first.ROOT.parent/'split'
DESIGN='9539fe2d0222483d3faad01d94d58bea3d5d12580c271d0bfc2ac76600cac39c'
RECEIPT='f3346086042ae0d449d2cd653fbd1ba0b813ce0ee47dbad3772601cfeb38e02d'


def remaining(jobs,pilot):
    all_jobs=[j for j in jobs if j[:2]==['standard','medium']]
    full={('standard','medium',f'U{i}',k,'lookout') for i in range(801,833) for k in brake.KINDS}
    prior={t for t in full if t[2] in ('U808','U812','U814','U822')}
    if len(all_jobs)!=96 or set(map(tuple,all_jobs))!=full or len(pilot)!=12 or set(map(tuple,pilot))!=prior:
        raise ValueError('standard matrix')
    return [j for j in all_jobs if j not in pilot]


def inputs():
    d,previous=first.inputs()
    t=first.ROOT/'三维'
    require(DESIGN==sha(t/'设计.json') and load(t/'设计.json')==previous
            and RECEIPT==sha(t/'回执.json'),'pilot changed')
    pilot=[j for mode,j in previous['jobs'] if mode=='split']
    jobs=remaining(load(brake.BASE/'设计.json')['jobs'],pilot)
    return d,dict(pilot=pilot,jobs=jobs,mode='split',design=DESIGN,receipt=RECEIPT,
        source=sha(Path(__file__)),plan=sha(ROOT/'plan.md'),device=False)


def label(j):
    return j[2]+'_'+j[3]


def verify(folder,j):
    r=load(folder/'回执.json')
    area=ex.old.folder(folder/'三维',j)/j[3]/j[4]
    require(r['mode']=='split' and r['result']['job']==j and r['raw']==sha(area/(j[2]+'-raw.npz'))
            and r['result']['link']==sha(area/(j[2]+'-link.json')),'partial receipt')
    return r


def task(root,model,d,j):
    final=root/label(j)
    if final.exists():return verify(final,j)
    partial=Path(tempfile.mkdtemp(prefix='partial_'+label(j)+'_',dir=root))
    path=partial/'三维'
    path.mkdir()
    area=ex.old.folder(path,j)/j[3]/j[4]/'mask/alert'
    ex.study.runs.e.previous.sim.tx.prepare(area,d['cfg']['maps'])
    r=first.run((path,model,d,'split',j))
    write(partial/'回执.json',r)
    verify(partial,j)
    partial.rename(final)
    return r


def launch(root,n):
    require(1<=n<=9 and root.name=='三维','worker count or path')
    d,spec=inputs()
    if root.exists():
        require(load(root/'设计.json')==spec,'different roster')
    else:
        root.mkdir()
        write(root/'设计.json',spec)
    model=ex.study.model()
    jobs=spec['jobs']
    with ProcessPoolExecutor(n) as pool:
        fs=[pool.submit(task,root,model,d,j) for j in jobs]
        for i,f in enumerate(as_completed(fs)):
            rec=f.result()
            print('receipt',i+1,'of',len(jobs),label(rec['result']['job']),flush=True)
    records=[verify(root/label(j),j) for j in jobs]
    require(inputs()==(d,spec),'spec changed')
    if (root/'回执.json').exists():require(load(root/'回执.json')==records,'different result')
    else:write(root/'回执.json',records)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
