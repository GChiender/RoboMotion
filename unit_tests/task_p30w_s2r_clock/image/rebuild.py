"""Re-run D1 locking before D2 and compare the evidence files only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from s2r_clock import image_run as run,image_regions as regions,image_controls as controls
run.offline()
source=Path(sys.argv[1])
with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
    new=Path(tmp)/'copy'
    run.main(new,'D1')
    if (new/'D1冻结.json').read_bytes()!=(source/'D1冻结.json').read_bytes():
        raise ValueError('D1 lock')
    run.main(new,'D2')
    regions.main(new)
    controls.controls(new)
    names={p.relative_to(new) for p in new.rglob('*') if p.is_file()}
    assert len(names)==16
    for n in names:
        assert (source/n).read_bytes()==(new/n).read_bytes(),n
    print('all numeric evidence identical',len(names))
