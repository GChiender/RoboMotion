"""Geometry-only route and interruption experiments on the original patrol maps."""
from itertools import pairwise,permutations
from math import ceil,dist,hypot,isfinite
from patrol30.route import clearance,path,clear
from s2r_frontier.map_verify import segment_margin,check

RADIUS=.8
BODY=hypot(.994,.616)/2
EPS=1.e-9
CASES=('normal','detour','blocked','isolated','reject')
def goals(s):return [s['start'],*s['points']]
def route_length(line):return sum(dist(a,b) for a,b in pairwise(line))
def near(scene,line):
    check(len(line)>=2,'missing segment')
    return min(segment_margin(scene,p,q) for p,q in pairwise(line))
def augment(s,boxes):return dict(s,boxes=[*s['boxes'],*boxes])

def block(p,half):
    x,y=p
    return [x-half,y-half,x+half,y+half,1.]

def barrier(s,i):
    p,q=goals(s)[0],goals(s)[i]
    a=max((0,1),key=lambda k:abs(p[k]-q[k]))
    middle=(p[a]+q[a])*.5
    lo,hi=middle-.05,middle+.05
    check(min(abs(p[a]-middle),abs(q[a]-middle))-.05>=RADIUS-EPS,'partition clearance')
    return [lo,0.,hi,s['size'][1],1.] if a==0 else [0.,lo,s['size'][0],hi,1.]

def insert(scene,line):
    samples=[]
    for p,q in pairwise(line):
        n=ceil(dist(p,q)/.02)
        for k in range(n):
            pos=[u+k*(v-u)/n for u,v in zip(p,q)]
            samples.append((min(dist(pos,x) for x in goals(scene)),pos))
    margin,pos=max(samples)
    check(margin>RADIUS+hypot(.05,.05),'no fault position')
    mark=block(pos,.05)
    changed=augment(scene,[mark])
    check(near(changed,line)<RADIUS-EPS and min(clearance(changed,x) for x in goals(scene))>=RADIUS-EPS,
          'fault must change path but leave endpoints')
    return mark

class Plan:
    """Best permutation on cached undirected pair paths. Station IDs refer to the original map."""
    def __init__(self,s):
        self.scene=s
        self.terminals=goals(s)
        w,h=s['size']
        check(isfinite(w) and isfinite(h) and w>0 and h>0 and len(self.terminals)==4 and
              len(set(map(tuple,self.terminals)))==4 and all(len(p)==2 and
              all(isfinite(u) and abs(u*5-round(u*5))<=EPS for u in p)
              for p in self.terminals) and clearance(s,s['start'])>=RADIUS-EPS,'map terminals')
        for l,b,r,t,z in s['boxes']:
            check(0<=l<r<=w and 0<=b<t<=h and isfinite(z) and z>0,'solids')
        self.edges={}
        self.candidates=[]

    def path(self,a,b):
        check(0<=a<=3 and 0<=b<=3 and a!=b,'edge')
        lo,hi=sorted((a,b))
        if (lo,hi) not in self.edges:
            x,y=self.terminals[lo],self.terminals[hi]
            s=self.scene
            line=None
            if min(clearance(s,x),clearance(s,y))>=RADIUS-EPS:
                try:line=path(s,x,y)
                except ValueError as error:
                    if str(error)!='no route':raise
                if line:
                    check(dist(line[0],x)<=EPS and dist(line[-1],y)<=EPS,"grid conversion")
                    line[0],line[-1]=x,y
                    check(route_length(line)>0 and near(s,line)>=RADIUS-EPS and
                          all(clear(s,u,v,RADIUS) for u,v in pairwise(line)),'invalid path')
            self.edges[lo,hi]=line
        line=self.edges[lo,hi]
        return line if a<b or line is None else line[::-1]

    def best(self,start=0,left=(1,2,3)):
        self.candidates=[]
        for order in permutations(left):
            points=(start,*order,0)
            legs=[self.path(a,b) for a,b in pairwise(points)]
            length=sum(map(route_length,legs)) if all(legs) else None
            self.candidates.append(dict(order=order,legs=legs,distance=length))
        available=[r for r in self.candidates if r['distance'] is not None]
        return min(available,key=lambda r:(round(r['distance'],9),r['order'])) if available else None

def interventions(original,choice):
    first,second,last=choice['order']
    s=original.scene
    marker=block(original.terminals[second],.15)
    wall=barrier(s,first)
    cut=insert(s,choice['legs'][1])
    return {'normal':[],'detour':[cut],'blocked':[marker],'isolated':[marker,wall],'reject':[wall]}

def remedy(original,choice,mode,extra):
    first,second,last=choice['order']
    s=augment(original.scene,extra)
    check(near(s,choice['legs'][0 if mode=='reject' else 1])<RADIUS-EPS,'stale route is illegal')
    tool=Plan(s)
    if mode=='reject':
        check(tool.path(0,first) is None,'not isolated')
        return s,None,[]
    check(clearance(s,tool.terminals[first])>=RADIUS-EPS,'fault at current position')
    if mode=='detour':
        full=tool.best(first,(second,last))
        if full:return s,full,tool.candidates
    else:
        check(tool.path(first,second) is None,'station unavailable')
    line=tool.path(first,0)
    if mode=='isolated':check(line is None,'return blocked')
    retreat=dict(order=(),legs=[line],distance=route_length(line)) if line else None
    return s,retreat,tool.candidates
