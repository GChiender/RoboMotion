"""Additional rotation-to-translation crossings. Exploratory after the main runs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import math,sys
from . import guard as g


def cases():
    jobs=[]
    prior=g.matrix()
    for k,(dx,dy,at) in enumerate([(2.2,.6,600),(1.8,1.4,1400),(.4,1.8,2600),(-2.,.4,5200)]):
        for sign in (1,-1):
            i=2*k+int(sign<0)
            code='P'+str(57+i)
            ground='plane'+code
            delta=round(sign*dy,2)
            s=dict(id=code,name='转向过渡'+code,size=[13.,10.],start=[6.,5.],
                   points=[[round(6.+dx,2),round(5.+delta,2)],[10.,8.],[1.6,8.]],
                   boxes=[[1.2,2.,3.+.2*i,3.,1.3],[8.,2.,9.,2.6 if code=="P60" else 3.,1.6],[9.,5.6,9.6,7.2,1.]])
            for j in prior[:16]:
                name='_'.join([code,j['model'],ground,j['mode']])
                job=dict(j,scene=s,name=name,terrain=ground,slope=sign*(.5+.2*k),
                     heading=math.degrees(math.atan2(delta,dx)),kind='arc',band=False,
                     load=1.+.4*i,start=at,limit=at+9800)
                jobs.append(job)
    return jobs


def run(out):
    out.mkdir()
    jobs=cases()
    root=Path(g.__file__).resolve().parents[3]
    f=[Path(__file__),Path(g.__file__),root/'unit_tests/task_p30w_s2r_initial/guard/arc.md']
    g.m.write(out/'design.json',dict(jobs=jobs,sources={str(p.relative_to(root)):g.m.sha(p) for p in f}))
    with ProcessPoolExecutor(max_workers=6) as pool:
        data=list(pool.map(g.simulate,[(out,j) for j in jobs]))
    g.m.write(out/'results.json',data)
    print('final',len(data),sum(r['bytes'] for r in data))


if __name__=='__main__':run(Path(sys.argv[1]))
