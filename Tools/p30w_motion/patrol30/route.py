"""Plan against a known metric map. Endpoint and segment clearance are Euclidean."""
from math import hypot,dist,ceil
from heapq import heappush,heappop
from functools import lru_cache

def clearance(scene,p):
    x,y=p
    w,h=scene['size']
    nearest=min(x,w-x,y,h-y)
    for l,b,r,t,_ in scene['boxes']:
        nearest=min(nearest,hypot(max(l-x,0.,x-r),max(b-y,0.,y-t)))
    return nearest

def clear(scene,p,q,radius=.8):
    # For disjoint convex polygons the closest pair contains a vertex.
    eps=radius-1e-9
    if min(clearance(scene,p),clearance(scene,q))<eps:return False
    if p==q:return True
    x,y=p;dx,dy=q[0]-x,q[1]-y
    length=dx*dx+dy*dy
    for l,b,r,t,_ in scene['boxes']:
        low,high=0.,1.
        for a,z,u,v in [(l,r,x,dx),(b,t,y,dy)]:
            if v==0:
                if not a<=u<=z:low=2.
            else:
                c,d=(a-u)/v,(z-u)/v
                low=max(low,min(c,d));high=min(high,max(c,d))
        if low<=high:return False
        for px,py in ((l,b),(r,b),(l,t),(r,t)):
            s=((px-x)*dx+(py-y)*dy)/length
            if 0<s<1 and hypot(x+s*dx-px,y+s*dy-py)<eps:return False
    return True

def path(scene,start,goal):
    def node(p):return tuple(round(x*5) for x in p)
    def pos(k):return [v/5 for v in k]
    a,b=node(start),node(goal)
    if any(dist(p,pos(node(p)))>1e-6 or clearance(scene,p)<.8-1e-9 for p in (start,goal)):
        raise ValueError('endpoint outside valid grid')
    if clear(scene,start,goal):return [list(start),list(goal)]
    todo=[(dist(a,b),0,a)]
    parent={a:None};cost={a:0}
    @lru_cache(None)
    def free(k):return clearance(scene,pos(k))>=.8-1e-9
    while todo:
        _,g,key=heappop(todo)
        if g!=cost[key]:continue
        if key==b:break
        for i,j in [(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(-1,-1),(1,-1)]:
            v=key[0]+i,key[1]+j
            val=g+hypot(i,j)
            if val>=cost.get(v,1e8) or not free(v):continue
            if not clear(scene,pos(key),pos(v)):continue
            cost[v]=val;parent[v]=key
            heappush(todo,(val+dist(v,b),val,v))
    if b not in parent:raise ValueError('no route')
    chain=[]
    while b is not None:
        chain.append(pos(b))
        b=parent[b]
    chain.reverse()
    out=chain[:1]
    idx=0
    while idx<len(chain)-1:
        idx=next(j for j in range(len(chain)-1,idx,-1) if clear(scene,chain[idx],chain[j]))
        out.append(chain[idx])
    return out

def itinerary(scene):
    legs=[]
    start=scene['start']
    for goal in [*scene['points'],scene['start']]:
        line=path(scene,start,goal)
        stops=[]
        for p,q in zip(line,line[1:]):
            n=ceil(dist(p,q)/2.6)
            for i in range(1,n+1):stops.append([a+(b-a)*i/n for a,b in zip(p,q)])
        if not stops:raise ValueError('empty leg')
        legs.append(stops)
        start=goal
    return legs
