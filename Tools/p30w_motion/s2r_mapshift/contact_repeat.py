"""Byte-level check in a fresh local directory under the approved evidence path."""
from tempfile import TemporaryDirectory
from subprocess import run
from datetime import datetime,timezone
from .contact_run import HERE,Path,sha,check

def repeat():
    ref=HERE/'正式'
    want={p.name:sha(p) for p in ref.iterdir() if p.suffix in {'.csv','.json'}}
    print(datetime.now(timezone.utc),len(want),flush=True)
    with TemporaryDirectory(dir=HERE) as temporary:
        dest=Path(temporary)/'new'
        run([str(HERE/'replay.sh'),'run',str(dest)],check=True)
        actual={p.name:sha(p) for p in dest.iterdir()}
        for k,v in sorted(want.items()):
            check(actual.get(k)==v,'repeat mismatch '+k)
            print(k,v)
        check(set(actual)==set(want) and bool(actual),'coverage')
        print(datetime.now(timezone.utc),'byte-identical',len(want))

if __name__=='__main__':repeat()
