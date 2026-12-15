"""Pinned inherited maps for the offline physical panel."""
from s2r_endtour.source import HERE as PRIOR,sha,require
from pathlib import Path
import csv,json
HERE=PRIOR.parents[1]/'task_p30w_s2r_obstruction/main'
PIN='205d534689b44339b724aef5eb6e39a0fbe6e3cb708de0ddd39b70d0870b96f5'
MODES=('normal','detour','blocked','isolated','reject','occluded')
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load():
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN,'parent')
    base=PRIOR.parent/'atlas/正式'
    objs,plans=[json.loads((base/(n+'.json')).read_text()) for n in ('几何','预案')]
    maps=read(PRIOR/'三十类/布局.csv')
    require(all(len({m[k] for m in maps})==30 for k in ('site','family','shape','grid_cm')) and len(maps)==30,'panel')
    return {m['site']:(m,objs[m['site']],plans[m['site']]) for m in maps}
def put(p,data):
    with p.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=1,allow_nan=False)
def partition(a,b):
    from math import ceil,dist
    n=ceil(dist(a,b)/2.8)
    require(n>0,'empty step')
    return [[x+(y-x)*k/n for x,y in zip(a,b,strict=True)] for k in range(1,n)]+[b]
def policy(reading,blocked):
    if reading=='closed' and blocked:return 'replan'
    if reading=='open' and not blocked:return 'go'
    return 'stop'
WEIGHTS=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/到位策略01/训练/policy.npz')
EXPECTED='de6380d9a994a870580be5e6085c4f1601409ec40bf19a0ba4946215717a46e4'
def model(arm):
    import numpy as np
    if arm=='baseline':return None
    require(arm=='policy' and sha(WEIGHTS)==EXPECTED,'model changed')
    with np.load(WEIGHTS,allow_pickle=False) as weights:return dict(weights)
