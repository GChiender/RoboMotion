"""Re-run the sealed refuge controller with one independent simulation-side packet gap."""
import json
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from s2r_initial.sites_run import offline
from s2r_rgb.inputs import require,sha
from .study import design,previous,HERE
from .fault_sensor import injection,ONSET

SITES=('R501','R502')
MODES=('rgb','range')
REFERENCE=HERE/'巡检'
ARM=Path('avoid_clear/lookout')
TEST=HERE.parent/'fault'


def report(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def locate(root,site):
    trace,=(root/ARM).rglob(f'{site}_sr9_flat_clean/trace.npz')
    return trace.parent


def save(tmp,dest,site):
    base=locate(tmp,site)
    for p in [*base.glob('*.npz'),*base.glob('*.json'),*base.parent.glob('*.npz'),
              *base.parent.glob('*.json'),*(tmp/ARM).glob(f'{site}-*.*')]:
        require(not (dest/p.name).exists(),'duplicate evidence')
        shutil.copyfile(p,dest/p.name)
    log=json.loads((base/'review.json').read_text())
    return dict(end=log['reason'],fault=log['fault'],last=log['events'][-1]['ms'],
                digests={p.name:sha(p) for p in sorted(dest.iterdir())})


def run(out):
    offline()
    cfg,model=design()
    require(cfg==json.loads((REFERENCE/'设计.json').read_text()),'baseline differs')
    out.mkdir()
    report(out/'设计.json',dict(onset_ms=ONSET,sites=SITES,modes=MODES,original=sha(REFERENCE/'设计.json'),
               plan=sha(TEST/'plan.md'),sensor=sha(Path(__file__).with_name('fault_sensor.py')),
               runner=sha(Path(__file__))))
    for site in SITES:
        for mode in MODES:
            tag=site+'_'+mode
            dest=out/tag
            dest.mkdir()
            with TemporaryDirectory(dir=out.parent) as temp:
                tmp=Path(temp)/'trial'
                previous.prepare(tmp,cfg,[site,'avoid_clear','lookout'])
                with injection(mode) as missed:
                    previous.job((tmp,model,cfg,site,'avoid_clear','lookout'))
                require(missed and missed[0]==ONSET,'fault did not reach sensor')
                info=save(tmp,dest,site)
                report(dest/'注入.json',dict(site=site,mode=mode,missed=missed,**info))
                print(tag,info['end'],info['fault'],info['last'],len(missed),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
