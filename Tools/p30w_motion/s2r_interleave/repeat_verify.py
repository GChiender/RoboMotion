"""Recreate the immutable diagnostic tables in a new local directory."""
from pathlib import Path
import sys,tempfile
from .repeat_sim import run as simulate,write,HERE,check,digest

def create(stage,folder,verify):
    if stage=='real':
        from .repeat_real import run
    elif stage=='sim':
        run=simulate
    else:raise ValueError('stage')
    generated=run()
    for name,records in generated.items():
        out=folder/(name+'.csv')
        write(out,records)
        if verify:check(digest(out)==digest(HERE/'正式'/out.name),'table mismatch '+name)
    print('MATCH' if verify else 'GENERATED',stage,len(generated),'tables')

if __name__=='__main__':
    stage,target=sys.argv[1:]
    if target=='verify':
        with tempfile.TemporaryDirectory() as d:create(stage,Path(d),True)
    else:create(stage,Path(target),False)
