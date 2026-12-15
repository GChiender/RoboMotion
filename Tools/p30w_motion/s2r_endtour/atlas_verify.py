"""Re-run layouts, LangGraph tasks, scoring and independent receipts under a temporary root."""
from tempfile import TemporaryDirectory
from .atlas_sources import HERE,Path,digest
from .atlas_run import run
from .atlas import check
from .atlas_audit import score

def manifest(folder):
    return {p.name:digest(p) for p in folder.iterdir() if p.is_file()}

def verify():
    with TemporaryDirectory(prefix='check-',dir=HERE) as root:
        dest=Path(root)/'output'
        run(dest)
        score(dest)
        ref=manifest(HERE/'正式')
        got=manifest(dest)
        check(got==ref,'different outputs '+str(sorted(
            p for p in set(ref)|set(got) if ref.get(p)!=got.get(p))))
        print('matched',len(ref),'of',len(got),flush=True)

if __name__=='__main__':verify()
