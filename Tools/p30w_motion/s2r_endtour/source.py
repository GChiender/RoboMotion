"""One continuous input schedule. Only source images repeat, never durations."""
from pathlib import Path
import sys,json
from unittest.mock import patch
from s2r_continuum import long_source as origin
from s2r_sameworld.run import HERE as PRIOR, PARENT as BASE, sha, require
from s2r_continuum.core import save
PIN='68c4c4139100e18540705fa197dc6ee721288d8c340f56c34f896204c505840c'
END=1_200_000_000_000
HERE=PRIOR.parents[1]/'task_p30w_s2r_endtour/main'

def stream():
    with patch.object(origin,'END',END):rows,due,sides,ids=origin.stream()
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and
       (due[:13464],sides[:13464],ids[:13464])==origin.model_inputs(BASE/'长测/输入.csv'),'prefix')
    return rows,due,sides,ids

def launch(dest):
    frames,due,sides,ids=stream()
    require(dest.is_absolute() and not dest.is_symlink() and dest.resolve()==dest,'output')
    dest.mkdir(mode=0o700)
    save(dest/'输入.csv',[dict(due=a,rear=b[0],front=b[1],jpeg=c) for a,b,c in zip(due,sides,ids,strict=True)])
    require(origin.model_inputs(dest/'输入.csv')==(due,sides,ids),'write')
    with (dest/'计划.json').open('x') as f:
        json.dump(dict(end_ns=END,pairs=len(frames),last_rear_ns=frames[-1][2],previous=PIN,
             old_source=sha(Path(origin.__file__)),source=sha(Path(__file__)),plan=sha(HERE/'plan.md'),
             inputs=sha(dest/'输入.csv'),device=False),f,indent=2)
    print('prepared',len(due),len(frames),frames[-1][2],flush=True)
if __name__=='__main__':launch(Path(sys.argv[1]))
