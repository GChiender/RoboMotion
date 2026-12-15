"""Two synthetic proposal branches, eight scenes, no physical or remote interface."""
from pathlib import Path
from functools import partial
from unittest.mock import patch
import sys
from s2r_dispatch import mission
from s2r_jointpatrol import experiment
from s2r_earlystop import fixtures
from s2r_foresight.panel_run import arm
from . import gate,run
from .run import HERE,G,origin,load,sha,require

ROOT=HERE/'接点'
SITES=('K601','K614')
MODES=('hybrid','gpt')
# fixture, challenged station, in-process source. The reader never gets the fixture.
EVENTS={'absent':('normal',1,None),'trip':('stuck',2,'trip'),'ok':('normal',0,'ok'),
        'stale':('normal',2,'old'),'copy':('normal',2,'copy'),'late':('normal',3,'late'),
        'red':('red1',1,'ok'),'common':('stuck',2,'ok')}
ORIGINAL=experiment.program
def program(site,batch,*,event):
    require(batch==origin.base.GROUPS[G],'scenario')
    return ORIGINAL(site,'guard_test_'+EVENTS[event][0])

def signal(event):
    _,idx,out=EVENTS[event]
    if out is None:return None
    return lambda ticket:arm(out if ticket.station==idx else 'ok')(ticket)

def spec(mode,event,sites=SITES):
    require(mode in MODES and event in EVENTS and tuple(sites) in (SITES,(SITES[0],),(SITES[1],)),'roster')
    design=run.plan(run.ROUTES[0])
    design['jobs']=[j for j in design['jobs'] if j[1] in sites]
    design['station']=dict(mode=mode,event=event,scenario=list(EVENTS[event]),offline=True,
        sources={p.name:sha(p) for p in (Path(__file__),Path(gate.__file__),HERE/'接点设计.md')})
    return design

def worker(args,*,mode,event):
    root,model,d,job=args
    b,s,k=job[:3]
    guard,reader,records=gate.connect(s,signal(event))
    base=mission.simulate
    modes=[]
    def simulate(job):
        require(job[1]==s and job[-1]=='normal','episode')
        modes.append(mode)
        return base((*job[:-2],mode,job[-1]))
    with patch.object(mission,'Guard',guard),patch.object(mission,'simulate',simulate),\
        patch.object(fixtures,'Reader',reader),patch.object(experiment,'program',partial(program,event=event)):
        result=origin.checked(args)
    folder=root/b/'medium'/k/'lookout'
    p,=folder.rglob(s+'_sr9_flat_clean/trace.npz')
    case=load(p.parent.parent/'case.json')
    require(modes==[mode] and case['mode']==mode,'model')
    report=folder/(s+'-contact.json')
    run.origin.write(report,dict(device=False,site=s,mode=mode,event=event,decisions=records))
    result['contact']=sha(report)
    return result

def simulate(dest,mode,event,sites=SITES):
    dest.mkdir(exist_ok=True,parents=True)
    run.invoke(dest/G,len(sites),spec(mode,event,sites),partial(worker,mode=mode,event=event))

def score(dest,out,mode,event,sites=SITES):
    with patch.object(experiment,'program',partial(program,event=event)):
        run.assess(dest/G,out,len(sites),spec(mode,event,sites))

if __name__=='__main__':
    action,directory,mode,event=sys.argv[1:5]
    dest=Path(directory)/event/mode
    if action=='run':simulate(dest,mode,event)
    elif action=='check':score(dest,dest/'核验',mode,event)
    else:raise ValueError('command')
