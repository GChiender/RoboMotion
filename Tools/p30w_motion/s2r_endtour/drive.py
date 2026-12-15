"""Measured-clock simulation. The dispatch graph cannot read how many frames remain."""
import sys,os
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from s2r_sameworld import run as previous,anchor,relay,bounded
from s2r_continuum import trial
from s2r_continuum.runclock_external import whole
from .source import PRIOR,BASE,HERE,sha,require,PIN
from .admission import reserve

SITES=tuple(f'V{n}' for n in range(701,733))
EXTRA=(('legacy','V708'),('legacy','V702'),('cut','V708'))
def admissible(arm,site):
    return (arm=='full' and site in SITES) or (arm,site) in EXTRA

def install(table,claim,key,entry):
    """Bind an immutable measured tape to a single offline trial, keeping the old route, camera and controller."""
    run=previous.run
    def process(dest,s):
        require(sha(previous.PARENT.parent/'SHA256SUMS')==previous.PIN and
                sha(Path(run.base.scene.loop.__file__))==previous.LOOP,'changed simulator')
        timeline=whole(table)
        require(len(timeline)==len(table) and min(timeline)==0,'crossed tick')
        last=max(timeline)
        require(0<=last-claim['exposure_ms']<140,'wrong last exposure')
        base=run.base
        clocks=base.clocks
        @contextmanager
        def limited(profile):
            require(base.timeline(profile)==timeline,'camera source')
            with clocks(profile):
                camera=base.route.Camera
                prior=camera.push
                def push(self,n,cam,stamp,ready,flag):
                    if stamp+cam*4-80<=last:return prior(self,n,cam,stamp,ready,flag)
                with patch.object(camera,'push',push):yield
        with trial.register(s,'pauseC','fresh'):
            register=run.registration
            extend=run.extend
            def transform(code):
                text=previous.instrument(extend(code),'normal')
                marker='    sid=scene'
                require(text.count(marker)==1,'unexpected trial')
                return text.replace(marker,"    require(limit==900000,'source bound')\n    limit=1209000\n"+marker)
            def registration():
                result=register()
                result['rate'].update(timing=key,treatment='endtour',delay_source=claim['measurement'])
                return dict(**result,sameworld=dict(arm='normal',clock=key,plan=sha(previous.HERE/'plan.md'),
                    code={k:sha(Path(previous.__file__).with_name(k+'.py')) for k in ('relay','ticket','run')},
                    parent=previous.PIN))
            with patch.object(run,'registration',registration),patch.object(run.window,'timeline',lambda _:timeline),\
                 patch.object(base,'clocks',limited),patch.object(run,'extend',transform):
                previous.capture.execute(dest,s,'pauseC')
    with patch.object(bounded,'run',process):entry()

def run_case(root,site,arm):
    require(admissible(arm,site) and os.environ.get('CUDA_VISIBLE_DEVICES')==''
       and root.is_absolute() and not root.exists() and root==root.resolve() and not root.is_symlink()
       and root.name==site and root.parent.name=='normal','unknown simulation')
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN,'changed baseline')
    old=arm=='legacy'
    horizon=900000 if old else 1200000
    if old:
        key=previous.CLOCK
        measurement=sha(BASE/'长测/整场.csv')
    else:
        from .timing import load_tape
        table,key,measurement=load_tape(arm)
    claim=dict(mode=arm,horizon_ms=horizon,exposure_ms=1200000 if arm=='full' else 900000,
       measurement=measurement,source=key,parent=PIN,offline=True,device=False,site=site,
       code={n:sha(Path(__file__).with_name(n+'.py')) for n in (('drive','admission','source') if old else
                                      ('drive','admission','source','timing'))},
       rule=sha(HERE/'dispatch.md'),plan=sha(HERE/'plan.md'))
    original=relay.Round.finish
    def authorize(self,t,*args):
        result=original(self,t,*args)
        if result:return True
        row=reserve(t,horizon)
        require(t==self.first['home'] and self.first['session']==args[0].g.key,'unsigned return')
        relay.write(self.folder/'budget.json',dict(**row,site=site,first=self.first['session'],route=self.first['route']))
        print('return decision',site,t,row['dispatch'],flush=True)
        # True ends the first mission at home. Absence of a second mission is DEFERRED, never a second success.
        return not row['dispatch']
    prior=previous.run.registration
    def registration():return dict(**prior(),endtour=claim)
    def start():anchor.simulate(root,site,'normal')
    with patch.object(relay.Round,'finish',authorize),patch.object(previous.run,'registration',registration):
        if old:start()
        else:install(table,claim,key,start)

if __name__=='__main__':run_case(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
