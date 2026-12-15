"""Rooted, offline, fresh-process equivalent. Exact byte parity required."""
from tempfile import TemporaryDirectory
from .motion_run import HERE,run,sha,check,Path
from .motion_impulse import prepost
from .motion_settle import settle
from .motion_grade import grade

def manifest(dest):
    return {p.name:sha(p) for p in dest.iterdir() if p.is_file()}

def verify():
    ref=manifest(HERE/'正式')
    with TemporaryDirectory(prefix='check-',dir=HERE) as scratch:
        dest=Path(scratch)/'output'
        run(dest)
        prepost(dest)
        settle(dest)
        grade(dest)
        trial=manifest(dest)
        check(trial==ref and manifest(HERE/'正式')==ref,'diff '+str(
            sorted(k for k in (ref.keys()|trial.keys()) if ref.get(k)!=trial.get(k))))
        print('exact matches',len(ref),'of',len(trial),flush=True)

if __name__=='__main__':verify()
