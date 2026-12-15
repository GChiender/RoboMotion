"""Bind actual per-pair times and an explicit rendering treatment."""
from functools import lru_cache
from s2r_isolation import clock as old
from s2r_isolation.clock import charges,actual,observations,project,delivered,MS,WARM,CALL,TTL
from .guard import HERE,PIN,PRIOR as PREVIOUS,sha,require,read
PLAN='e08749ff50047a256b17b62d9e44472d1887a74d4e52165167f31191e6b334ff'
def resolution(arm):
    require(arm in ('prior','pilot','point','area'),'unregistered profile')
    return 2 if arm in ('area','pilot') else 1
@lru_cache(None)
def path(arm):
    resolution(arm)
    if arm in ('prior','pilot'):return old.path('isolated')
    from .pins import FRESH
    file=HERE/'实测/整场.csv'
    require(sha(file)==FRESH,'fresh evidence')
    return file
@lru_cache(None)
def trace(arm):
    f=observations(2,None)
    require(len(f)==8074,'duration')
    tape=read(path(arm))
    data=charges(tape,[x[5]-f[0][5] for x in f])
    table=list(project(f,data))
    for n,(r,j) in enumerate(zip(table,actual(table),strict=True)):
        r.update(measure_seq=j,cycle=(4473+n)//5301)
    return table
