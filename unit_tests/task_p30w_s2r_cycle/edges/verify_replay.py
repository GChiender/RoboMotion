"""Repeat the complete offline export into disposable local storage and compare all products."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

lab, out = map(Path, sys.argv[1:])
here = Path(__file__).resolve().parent
code = here.parents[2]/'Tools/p30w_motion/s2r_cycle/edge_audit.py'
with tempfile.TemporaryDirectory() as root:
    target = Path(root)/'new'
    subprocess.run([sys.executable, '-B', str(code), str(lab), str(target)], check=True)
    for name in ('同轴时延.md', '复核索引.json', '逐轴.csv', '逐边沿.csv'):
        data = (target/name).read_bytes()
        if data != (out/name).read_bytes():
            raise ValueError('drift '+name)
        print(name, hashlib.sha256(data).hexdigest())
with (out/'逐轴.csv').open(encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
for key, expected in [('手动轮驱_ms', 8), ('卸力_ms',25), ('中止转向_ms',13)]:
    n = sum(len(r[key].split(' / ')) for r in rows if r[key])
    if n != expected:
        raise ValueError(key)
    print(key, n)
