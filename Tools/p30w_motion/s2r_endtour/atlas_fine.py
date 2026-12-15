"""Post-run 5 cm feasibility witnesses, independent of A* and the agent."""
from collections import deque,defaultdict
from math import dist
import numpy as np
from .atlas import goals,near,RADIUS,EPS,check,augment
from .atlas_sources import save,write,read,json,HERE,digest

class Fine:
    def __init__(self,s):
        self.scene=s
        w,h=s['size']
        x=np.arange(round(w*20)+1)[None,:]/20
        y=np.arange(round(h*20)+1)[:,None]/20
        def valid(dx,dy):
            allowed=(x>=.8-EPS)&(x+dx<=w-.8+EPS)&(y>=.8-EPS)&(y+dy<=h-.8+EPS)
            for l,b,r,t,_ in s['boxes']:
                u=np.maximum(np.maximum(l-x-dx,x-r),0.)
                v=np.maximum(np.maximum(b-y-dy,y-t),0.)
                allowed&=(u*u+v*v>=(RADIUS-EPS)**2)
            return allowed
        free=valid(0.,0.)
        horizontal=valid(.05,0.)
        vertical=valid(0.,.05)
        # Each horizontal connected run is a node. Keep one vertical edge per run pair.
        label=np.cumsum(free & ~np.roll(horizontal,1,axis=1)).reshape(free.shape)
        label[~free]=0
        self.label=label
        self.links=defaultdict(list)
        i,j=np.where(vertical)
        a=label[i,j]
        b=label[i+1,j]
        check(a.min(initial=1)>0 and b.min(initial=1)>0,'span')
        change=np.flatnonzero((a!=np.roll(a,1))|(b!=np.roll(b,1)))
        for k in set([0,*change]) if len(a) else ():
            x,y=int(j[k])/20,int(i[k])/20
            y1=(int(i[k])+1)/20
            self.links[a[k]].append((b[k],[x,y],[x,y1]))
            self.links[b[k]].append((a[k],[x,y1],[x,y]))

    def line(self,start,end):
        def at(p):
            x,y=[round(z*20) for z in p]
            return self.label[y,x] if 0<=y<len(self.label) and 0<=x<len(self.label[0]) else 0
        a,b=at(start),at(end)
        if not a or not b:return None
        q=deque([a])
        prev={a:None}
        while b not in prev and q:
            k=q.popleft()
            for m,u,v in self.links[k]:
                if m not in prev:prev[m]=(k,u,v);q.append(m)
        if b not in prev:return None
        line=[end]
        while b!=a:
            b,u,v=prev[b]
            line.extend([v,u])
        line.append(start)
        out=[]
        for p in reversed(line):
            if out and p==out[-1]:continue
            if len(out)>1 and any(out[-2][i]==out[-1][i]==p[i] for i in (0,1)):out.pop()
            out.append(p)
        check(near(self.scene,out)>=RADIUS-EPS,'invalid 5 cm witness')
        return out

def refine(dest):
    rooms=json.loads((dest/'几何.json').read_text())
    design=json.loads((dest/'预案.json').read_text())
    details=[]
    witness={}
    for r in read(dest,'任务'):
        k=r['site']
        mode=r['mode']
        if mode not in ('detour','blocked') or r['outcome'] not in ('stopped','returned'):continue
        if mode=='blocked' and r['outcome']=='returned':continue
        s=augment(rooms[k],design[k][mode]['extra'])
        g=Fine(s)
        terminals=goals(s)
        first,*todo=design[k]['normal']['result']['order']
        indices=[0,*todo] if mode=='detour' else [0]
        routes={i:g.line(terminals[first],terminals[i]) for i in indices}
        witness[k+'-'+mode]=routes
        details.append(dict(site=k,mode=mode,original=r['outcome'],first=first,home=int(routes[0] is not None),
            both=int(mode=='detour' and all(routes.values())),legs=sum(bool(p) for p in routes.values())))
    save(dest,'复查',details)
    write(dest/'细网格.json',witness)
    return dict(count=len(details),complete=sum(r['both'] for r in details),
         home=sum(r['home'] for r in details if r['original']=='stopped'),
         trapped=sum(r['original']=='stopped' for r in details),plan=digest(HERE/'补查.md'))
