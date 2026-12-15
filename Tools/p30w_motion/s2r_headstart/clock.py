"""Bind actual per-pair times and an explicit rendering treatment."""
from functools import lru_cache
from s2r_isolation import clock as old
from s2r_isolation.clock import charges,actual,observations,project,delivered,MS,WARM,CALL,TTL
from .source import HERE,PIN,PRIOR as PREVIOUS,sha,require,read
from . import delay
PLAN='fae786a80c34bb55847c3a715f7b424b907e2e9b4145179e4a15325bef9285f3'
def resolution(arm):
    require(arm in ('ahead','stall'),'unregistered profile')
    return 2
@lru_cache(None)
def path(arm):
    resolution(arm)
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
    table=list(project(f,delay.profile(arm,[int(x[5]) for x in f],data)))
    for n,(r,j) in enumerate(zip(table,actual(table),strict=True)):
        r.update(measure_seq=j,cycle=(4473+n)//5301)
    return table
