"""Independent CSV checks and compact summaries."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

out=Path(sys.argv[1])
x=pd.read_csv(out/'回放.csv')
r=pd.read_csv(out/'轨迹.csv')
z=r[r.included==1]
q=x.merge(z,on=['id','scenario'],validate='many_to_one')
assert len(q)==len(x)==66792+26*197
assert len(z)==290 and len(r)==346
assert not x.duplicated(['id','mode','direction','level']).any()
assert not q[(q['mode']=='original')&(q.different==1)].shape[0]
assert ((q.event=='hit')==((q.ms>q.onset)&((q.ms<q.first80_abs_ms)|q.first80_abs_ms.isna()))).all()
print(r.groupby(['scenario','reason','included'],dropna=False).agg(n=('id','size'),unique=('plant_sha','nunique'),across=('spans_break','sum'),cross=('first80_abs_ms','count')))
print(z[z.onset.notna()].plant_sha.nunique(),z[z.onset.notna()].site.nunique())
print('direct',q.direct.sum())
def stats(v):
    cols=['refused','premature','false','quiet','hit','late','miss']
    y=v.copy()
    for c in cols:y[c]=(v.event==c).astype(int)
    return y
y=stats(q)
events=['refused','premature','false','quiet','hit','late','miss']
def group(keys,sel,detail=False):
    g=y[sel].groupby(keys,sort=False)
    z=g[events+['different']].sum()
    return z.join(g.agg(n=('id','size'),lag_min=('lag_ms','min'),lag_max=('lag_ms','max'),earlier=('shift_ms','min'),later=('shift_ms','max'),min_ms=('ms','min')))
real=['original','live','fixed','live_block','fixed_block']
basic=group(['mode','direction'],y['mode'].isin(real))
print(basic.to_string())
print(group(['mode','level'],~y['mode'].isin(real)).to_string())
print(group(['mode','level','direction'],(y.level==.125)&(~y['mode'].isin(real))).to_string())
print('events per site')
print(y[y['mode'].isin(real)&~y.event.isin(['hit','quiet'])][['id','site','mode','ms','onset','event','level']].head(20))
if len(sys.argv)>2:
    group(['mode','level','direction','scenario'],y.level.notna()).to_csv(out/'按条件.csv',encoding='utf-8-sig',mode='x')
    group(['mode','level'],~y['mode'].isin(real)).to_csv(out/'压力汇总.csv',encoding='utf-8-sig',mode='x')
    basic.to_csv(out/'静止复算.csv',encoding='utf-8-sig',mode='x')
