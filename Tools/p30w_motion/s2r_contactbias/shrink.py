"""Sensitivity analysis. Use all predeclared phase offsets, never a best-start subset."""
from . import experiment as exp,score
from .source import *
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import multiprocessing,sys,tempfile
PHASES=HERE.parent/'phase/正式/轨迹.csv'
def one(job):
    offset,case=job
    with patch.object(exp,'starts',lambda t,on,off:exp_starts(t,on+offset*exp.MS,off)):
        return exp.run_case(case)
exp_starts=exp.starts
def run(dest,n):
    require(sha(PHASES)=='19656aa9f6e89dc96bdf06fe042c68c2a94b74f4a42dd6bb3ba0b584937889ab','phase starts')
    items=list(exp.cases())
    params,records=exp.fit(min([i for i in items if i[0]!='D1'],key=lambda i:int(i[4][0][1]['start_ns'])))
    a,z=params['att']
    exp.params=dict(gap120=exp.ZERO,quarter=(a*.25,z),half=(a*.5,z),three=(a*.75,z),att=(a,z))
    ref=[r for r in read(PHASES) if r['arm']=='gap120']
    exp.base={(r['clip'],int(r['seed_ns'])):r for r in ref}
    require(len(exp.base)==440,'windows')
    offsets=[0,150,300,450]
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:
        runs=list(pool.map(one,[(t,x) for t in offsets for x in items]))
    dest.mkdir()
    for i,name in enumerate(['逐窗','摘要']):
        rows=[dict(shift=offsets[j//len(items)],**r) for j,s in enumerate(runs) for r in s[i]]
        require(len(rows)==440*13*(4 if i==0 else 1),'coverage')
        dump(dest/(name+'.csv'),rows)
    put(dest/'方案.json',dict(source={p.name:sha(p) for p in (Path(__file__),Path(exp.__file__),HERE/'缩放.md',PHASES)}))
def group(args):
    t,d=args
    with tempfile.TemporaryDirectory() as s:
        p=Path(s)
        (p/'物理').mkdir()
        dump(p/'物理/逐窗.csv',[r for r in read(d/'逐窗.csv') if int(r['shift'])==t])
        score.run(p/'对照',p)
        return {name:[dict(shift=t,**r) for r in read(p/'对照'/name)] for name in ('分组.csv','初筛.csv','各轴.csv')}
def tables(dest):
    with ProcessPoolExecutor(4) as pool:groups=list(pool.map(group,[(t,dest) for t in (0,150,300,450)]))
    for name in groups[0]:dump(dest/name,[r for part in groups for r in part[name]])
if __name__=='__main__':
    dest=Path(sys.argv[1])
    run(dest,int(sys.argv[2]));tables(dest)
