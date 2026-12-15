"""Apply narrow instrumentation to the pinned, existing simulation without modifying legacy code."""
from pathlib import Path
import os,sys
from unittest.mock import patch
from s2r_rate import capture
from s2r_unified import run
from s2r_continuum import endurance,trial
from s2r_continuum.runclock_external import whole
from s2r_continuum.core import sha,require,HERE as PARENT
HERE=PARENT.parents[1]/'task_p30w_s2r_sameworld/main'
PIN='bf766c289743d2a8bea48d62dfde3c7e1a4ddb6c97b6963939eea788e8496c27'
CLOCK='a487f34852046884c7832a8d47ed8189b3cadccdc0bd28db6881e9acbfeb4696'
LOOP='94ece5cc8adeb468fceb961c28fb23c16a9d946c8e18e3ca5d0969906989023b'

def instrument(code,arm):
    def edit(a,b):
        nonlocal code
        require(code.count(a)==1,'unknown upstream loop')
        code=code.replace(a,b)
    edit('    q=w.data.qpos',f"""    from s2r_sameworld.relay import Round
    jobs=Round(folder,{arm!r},w,probe,cam,m)
    q=w.data.qpos""")
    edit('    for t in range(0,limit,20):','    for t in range(0,limit,20):\n        jobs.tick(t,w,probe,cam,m)')
    edit("        hazard=vision", "        ok=jobs.authorize(t,cam,m,ok)\n        hazard=vision")
    edit("""                im=gc.panel(truth,1000+int(sid[1:])*7+station)
                inp=gc.classify(im)
                im.save(folder/f'station{station+1}.png')""",
         """                im=gc.panel(truth,1000+int(sid[1:])*7+station) if jobs.cut is None else None
                inp=jobs.picture(station+1,im,t,last,a,gc)""")
    edit("            if r['complete']:end='complete';break","""            if r['complete']:
                if jobs.finish(t,a,events,checks,replies,tasks,w,m,cam,cmd):
                    end='complete'
                    break
                a=jobs.again(a,scene,cam)
                hook=Adapter(a)
                idx=0
                inp=last=None
                phase=0
                permit=False
                ok=False
                r=dict(r,index=0,permit=False)""")
    edit('    a.close()','    jobs.save(a,t,end,m)\n    a.close()')
    return code

def execute(root,site,arm):
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and root.is_absolute() and not root.exists()
        and arm in ('normal','copy','contact','before','after'),'offline only or reused case')
    require(sha(PARENT.parent/'SHA256SUMS')==PIN and sha(Path(run.base.scene.loop.__file__))==LOOP,'version')
    src=PARENT/'延长/逐对.csv'
    require(sha(src)==CLOCK,'unbound tape')
    table=endurance.parse(src)
    if arm in ('before','after'):
        require(site=='V702','stress site')
        target=412200+(-600 if arm=='before' else 600)
        delayed=[]
        for row in table:
            i,f,r,q,at,err=row
            if f>=target*1000000:
                at+=480000000
            delayed.append((i,f,r,q,at,err))
        table=delayed
    timeline=whole(table)
    original=run.extend
    with trial.register(site,'pauseC','fresh'):
        old=run.registration
        def registration():
            return dict(**old(),sameworld=dict(arm=arm,clock=CLOCK,plan=sha(HERE/'plan.md'),
                code={k:sha(Path(__file__).with_name(k+'.py')) for k in ('relay','ticket','run')},parent=PIN))
        with patch.object(run,'registration',registration),patch.object(run.window,'timeline',lambda _:timeline),patch.object(
             run,'extend',lambda code:instrument(original(code),arm)):
            capture.execute(root,site,'pauseC')
if __name__=='__main__':execute(Path(sys.argv[1]),*sys.argv[2:])
