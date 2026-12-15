import hashlib
from pathlib import Path
t=Path(__file__).resolve().parent.relative_to(Path.cwd())
s=Path('Tools/p30w_motion')
deps=[s/p for p in ('s2r_camloop/boot_source.py','s2r_camloop/boot.py','s2r_transfer/sessions.py','s2r_split/link_source.py','s2r_split/link.py')]
items=deps+list((s/'s2r_headstart').glob('transport*.py'))+[p for p in t.rglob('*') if p.is_file() and p.name!='SHA256SUMS']
assert not list(t.glob('tmp.*'))
with (t/'SHA256SUMS').open('x') as f:
    for p in sorted(items):
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p,sep='  ',file=f)
