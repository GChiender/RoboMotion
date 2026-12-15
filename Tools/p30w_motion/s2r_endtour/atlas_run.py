"""Run a fixed set of new local patrol and interruption tasks in memory."""
import json,sys
from .atlas import CASES,check
from .atlas_agent import issue,bindings
from .atlas_design import geometry
from .atlas_sources import save,write,digest,HERE,Path,DATABASE,GEOMETRY

TABLES=('任务','事件','路径','站点')
def lock(dest):
    pin=json.loads((dest/'布局冻结.json').read_text())
    check(pin['map_sha']==digest(GEOMETRY) and pin['database']==DATABASE and pin['plan']==digest(HERE/'plan.md')
       and all(digest(dest/k)==v for k,v in pin['data'].items())
       and all(digest(Path(__file__).with_name(k))==v for k,v in pin['source'].items()),'layout seal')
    return dict(layout=digest(dest/'布局冻结.json'),engine=bindings(),source={p.name:digest(p) for p in
                  [Path(__file__),Path(__file__).with_name('atlas_agent.py')]})

def agents(dest):
    pin=lock(dest)
    geometry=json.loads((dest/'几何.json').read_text())
    configs=json.loads((dest/'预案.json').read_text())
    tables=[[] for _ in TABLES]
    for i,k in enumerate(sorted(geometry)):
        for mode in CASES:
            row,events,lines,visits=issue(k,mode,geometry[k],configs[k])
            for table,new in zip(tables,([row],events,lines,visits),strict=True):table.extend(new)
        if i%50==0 or i==len(geometry)-1:print('dispatched',i+1,k,flush=True)
    check(pin==lock(dest),'changed input')
    for key,rows in zip(TABLES,tables,strict=True):
        save(dest,key,rows)
        print(key,len(rows))
    pin['tables']={name:digest(dest/(name+'.csv')) for name in TABLES}
    write(dest/'工单冻结.json',pin)

def run(dest):
    geometry(dest)
    agents(dest)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[2]=='agent':agents(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]))
