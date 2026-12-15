"""New room geometries. Compile and commit their routes before the first integration."""
from . import patrol
from .source import *
from s2r_endtour.atlas import Plan,near
from s2r_obstruction.route import compile_route
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,hashlib,sys
NAMES=['交错隔墙','双排货架','立柱通道','设备岛','折线走廊','分区库房']
def room(i):
    if not 0<=i<34:raise ValueError('room')
    a,b=i%6,i//6
    w=10.2+.4*a;h=8.4+.4*b
    k=b%3
    c=round(w*2.5)/5
    u=3.1+b*.15;v=w-3.1-b*.10
    y=h/2+.3*(k-1)
    layouts=[
      [[u,0,u+.35,h-2.3-.2*k,1.4],[v,2.5+.2*(b%2),v+.3,h,1.6]],
      [[2.6,2.4,w-2.4-.35*k,2.9,1.4],[2.4+.35*(b%2),h-3.1,w-2.4,h-2.5,1.2],
       [0,y-.2,1.15+.15*b,y+.2,1.4]],
      [[x-.24,d-.24,x+.24,d+.24,2.] for x in (u,c,v) for d in (2.5,y,h-2.4)]
       +[[c-.20,0,c+.20,.65+.12*b,1.]],
      [[u,2.4,v,h-2.5,1.1],[c-.4,0,c+.4,.55+.08*b,1.2],[0,y-.3,1.3+.1*b,y+.3,1.]],
      [[u,0,u+.35,y+.1,1.4],[u+.35,y-.3,v,y+.1,1.3],[v,y-.3,v+.35,h-2.3,1.2]],
      [[0,y-.2,c-.95,y+.2,1.1],[c+1.25,y-.2,w,y+.2,1.1],[c-.2,0,c+.2,y-2.35,1.4],[c-.2,y+2.45,c+.2,h,1.4]]
    ]
    rnd=lambda row:[round(z,3) for z in row]
    return NAMES[a],dict(size=rnd([w,h]),start=[1.2,1.2],points=[rnd([w-1.2,1.2+.2*k]),
        rnd([w-1.2-.2*(b%2),h-1.2]),rnd([1.2,h-1.2])],boxes=[rnd(r) for r in layouts[a]])
def layout(i):
    name,s=room(i)
    plan=Plan(s).best()
    require(plan is not None and len(compile_route(plan))<=48,'unreachable '+str(i))
    require(min(near(s,leg) for leg in plan['legs'])>=.8-1e-9,'margin')
    plan=dict(plan,order=list(plan['order']))
    site=f'H{i+1:02}'
    fingerprint=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()
    return dict(site=site,label=name+str(i//6+1),family=name,shape=fingerprint),s,dict(normal=dict(result=plan),detour=dict(extra=[]),blocked=dict(extra=[]))
def design(n):
    prior=patrol.panel()[::6]
    old=json.loads((patrol.src.MAPS/'几何.json').read_text())
    # Exclude duplicates based on static floor plan, even with other stations.
    def key(s):return tuple(s['size']),tuple(sorted(tuple(r[:4]) for r in s['boxes']))
    keys={key(s) for s in old.values()}
    with ProcessPoolExecutor(n) as pool:entries=list(pool.map(layout,range(34)))
    fresh={key(e[1]) for e in entries}
    require(len(fresh)==34 and not fresh&keys,'duplicate room')
    return [[e[0]['site'],arm,'stable',p[3],e,p[5]] for e,p in zip(entries,prior,strict=True) for arm in ('normal','lag')]
def run(out,n):
    rows=design(n)
    out.mkdir()
    put(out/'计划.json',dict(program=sha(Path(__file__)),base=patrol.stamp(),jobs=rows))
    rows=json.loads((out/'计划.json').read_text())['jobs']
    for arm in ('normal','lag'):(out/arm).mkdir()
    errors=[]
    with ProcessPoolExecutor(n) as pool:
        todo={pool.submit(patrol.task,out,r):r[:2] for r in rows}
        for i,f in enumerate(as_completed(todo),1):
            try:print(i,todo[f],f.result(),flush=True)
            except Exception as exc:
                if not errors:__import__('traceback').print_exc()
                errors.append([todo[f],str(exc)])
    if errors:put(out/'异常.json',errors)
    require(not errors,'simulation failed')
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
