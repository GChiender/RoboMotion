import hashlib
from pathlib import Path
t=Path(__file__).resolve().parent.relative_to(Path.cwd())
s=Path('Tools/p30w_motion')
deps=[s/'s2r_headstart'/name for name in ('transport.py','transport_bench.py')]
items=deps+list((s/'s2r_headstart').glob('stripe*.py'))+[p for p in t.rglob('*') if p.is_file() and p.name!='SHA256SUMS']
assert not list(t.glob('tmp.*'))
with (t/'SHA256SUMS').open('x') as f:
    for p in sorted(items):
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p,sep='  ',file=f)
