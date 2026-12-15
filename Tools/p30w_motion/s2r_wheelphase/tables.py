"""Equal weights for clips and within-clip mean squares. No rephasing."""
from collections import defaultdict
import numpy as np
from .source import *
from .roll import FIELDS,ref
import sys
def mean(x):
    if not x or not all(len(y) and np.isfinite(y).all() for y in x):raise ValueError('missing clip')
    return float(np.sqrt(np.mean([np.mean(np.square(y)) for y in x])))
def screen(x,y):
    if len(x)!=2 or not len(y) or not all(np.isfinite(z) and z>=0 for z in [*x,*y]):raise ValueError('incomplete')
    return max(x)<1. and max(y)<=1.10
def partition(c):
    return ('left' if c.startswith('左') else 'right') if c in ref.PURE else ('D' if c.startswith('D') else 'other')
def tags(c):
    label=partition(c)
    return [c,label]+(['pure'] if c in ref.PURE else [])
def run(out,root=HERE):
    groups=defaultdict(lambda:defaultdict(list))
    raw=read(root/'物理/逐窗.csv')
    for x in raw:
        for g in tags(x['clip']):groups['seed',int(x['grid']),0,int(x['ms']),g,x['arm']][x['clip']].append(x)
    for name,lag in [('延伸',0),('轮时差',5.5)]:
        for x in read(root/name/'长窗.csv'):
            for g in tags(x['clip']):
                groups['long',lag,int(x['skip']),int(x['ms']),g,x['arm']][x['clip']].append(x)
    results={}
    for key,r in groups.items():
        fields=list(FIELDS)+['hip_'+s for s in ref.LEGS]+['speed_'+s for s in ref.LEGS]
        vals={k:mean([[float(x[k]) for x in y] for y in r.values()]) for k in fields}
        results[key]=dict(kind=key[0],condition=key[1],skip=key[2],ms=key[3],cohort=key[4],arm=key[5],
            clips=len(r),windows=sum(map(len,r.values())),over=sum(float(x['worst'])>.02 for y in r.values() for x in y),**vals)
    verdict=[]
    for k,r in results.items():
        if k[4]!='pure' or k[-1]=='four' and (k[0]!='long' or k[1]==0):continue
        facts={}
        for g in ('left','right','other','D') if k[0]=='long' else ('left','right','other'):
            v=results[k[:4]+(g,k[5])]
            b=results[(k[0],0 if k[0]=='long' else k[1],k[2],k[3],g,'four')]
            require(v['windows']==b['windows'],'paired')
            for col in FIELDS:facts[g+'_'+col]=v[col]/b[col]
        worst=max(facts,key=facts.get)
        verdict.append(dict(kind=k[0],condition=k[1],skip=k[2],ms=k[3],arm=k[5],left=facts['left_hip'],right=facts['right_hip'],
            worst=worst,ratio=facts[worst],pass_screen=int(screen([facts['left_hip'],facts['right_hip']],list(facts.values())))))
    out.mkdir()
    dump(out/'分组.csv',list(results.values()))
    dump(out/'筛查.csv',verdict)
    # Each joint feedback estimate uses the same held raw MIT clock; no independent delay inference.
    samples=[]
    wide=defaultdict(dict)
    for r in raw:
        if r['ms']=='120' and r['arm'] in ('four','gap120','smooth','pair120'):
            wide[r['clip'],r['grid'],r['b_ns']][r['arm']]=r
    for (clip,grid,at),group in wide.items():
        v=group['four']
        samples.append(dict(clip=clip,grid=grid,at_ns=at,ms=int(v['ms0']),phase=v['part'],
          **{arm+'_'+f:r[f] for arm,r in group.items() for f in FIELDS}))
    dump(out/'配对.csv',samples)
if __name__=='__main__':run(Path(sys.argv[1]))
