"""Regenerate every evidence table in local temporary storage."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from . import patch_run,patch_d,patch_z,patch_results
from .patch_source import HERE,digest,check

def replay(dest,verify):
    for stage in [patch_run,patch_z,patch_d,patch_results]:
        stage.run(dest)
    output=sorted(dest.glob('*.csv'))
    check(len(output)==17,'table count')
    if verify:
        check([p.name for p in output]==sorted(p.name for p in (HERE/'正式').glob('*.csv')),'table list')
        for f in output:
            check(digest(f)==digest(HERE/'正式'/f.name),f.name)
        print('MATCH 17 tables')

if __name__=='__main__':
    if sys.argv[1]=='verify':
        with TemporaryDirectory() as d:replay(Path(d),True)
    else:
        path=Path(sys.argv[1])
        path.mkdir()
        replay(path,False)
