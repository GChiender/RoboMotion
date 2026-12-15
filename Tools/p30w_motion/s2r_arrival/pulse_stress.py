"""One-for-one reuses the frozen fork experiment, replacing only the offline hold."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from s2r_arrival import pulse,drift_traction as fork
from s2r_mission.branch import read,csv_out,require,m

PLAN=pulse.PLAN.parent.parent/'stress/plan.md'


def window(*args):
    require(args==(32,0,3.5,2),'baseline changed')
    return pulse.controller()


def run(job):
    # Modify only this worker's in-memory constructor while reusing the established simulator.
    with patch.object(fork.drift,'controller',window):
        return fork.trial(job)


def spec(root):
    return dict(source=m.sha(root/'SHA256SUMS'),controls=m.sha(Path(pulse.__file__)),
                pulse_plan=m.sha(pulse.PLAN),source_fork=m.sha(Path(fork.__file__)),
                plan=m.sha(PLAN),code=m.sha(Path(__file__)),conditions={k:list(v) for k,v in fork.CASES.items()},
                arms=list(fork.ARMS),window=fork.LENGTH,declared_clock_ms=20)


def main(root,out):
    src=root/'early'
    rows=[r for r in read(root/'early.csv') if r['threshold']=='3.5']
    require(len(rows)==3 and all(r['strict']=='1' for r in rows),'reference')
    maps=m.load(src/'K32-0-sr9-T3.5/sync100/late/45/normal/normal/bounded/地图.json')
    out.mkdir()
    m.write(out/'manifest.json',spec(root))
    with ProcessPoolExecutor(3) as pool:
        result=list(pool.map(run,[(maps[r['site']],r,src,out)for r in rows]))
    csv_out(out/'fork.csv',result)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
