"""Load measured per-observation latency. Missing or late inputs never get recycled."""
from .factor import HERE,PREVIOUS,PIN,sha,require,read
from s2r_interleave.clock import MS,CALL,TTL,WARM,observations,project,delivered
from s2r_interleave.pins import SUSTAINED
from functools import lru_cache
PLAN='f4e02c7a96e46a06023b2f6d018da9b2d000e864ac2d060aaca6c6f9e47f7145'

def charges(rows,due):
    previous=-10**10
    result=[]
    for k,(row,expected) in enumerate(zip(rows[8:],due,strict=True)):
        seq,index,order,start,end=(int(row[key]) for key in ('seq','index','order','due_ns','finish_ns'))
        require(seq==(k+4473)%5301 and k==index==order-8 and start==expected and end>max(previous,start),'timing record')
        result.append(end-start)
        previous=end
    return result

def event_window(reference,count):
    return 20*count>=reference+1440

@lru_cache(None)
def path(arm):
    if arm=='history':raw,digest=PREVIOUS/'长测/长测.csv',SUSTAINED
    elif arm=='isolated':
        from .pins import FRESH
        raw,digest=HERE/'实测/整场.csv',FRESH
    else:raise ValueError('unexpected run')
    require(sha(raw)==digest,'evidence changed')
    return raw

@lru_cache(None)
def trace(arm):
    f=observations(2,None)
    require(len(f)==8074,'duration')
    data=charges(read(path(arm)),[x[5]-f[0][5] for x in f])
    table=list(project(f,data))
    for n,(r,j) in enumerate(zip(table,actual(table),strict=True)):
        r.update(measure_seq=j,cycle=(4473+n)//5301)
    return table

def actual(rows):
    return [(x['seq']-7+4473)%5301 for x in rows]
