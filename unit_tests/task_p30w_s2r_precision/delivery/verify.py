import sys,re,hashlib,json
from pathlib import Path
t,out=map(Path,sys.argv[1:])
final=t/'final_verify'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for p in final.glob('*'):
    q=out/p.name
    if p.name in ('source.json','证据.json'):
        a,b=json.loads(p.read_text()),json.loads(q.read_text())
        if p.name=='source.json':
            assert a.pop('logic')==sha(Path('Tools/p30w_motion/s2r_precision/delivery.py'))
            assert b.pop('logic')==hashlib.sha256((t/'before_runs.py').read_bytes().split(b'\n\ndef runs')[0]+b'\n').hexdigest()
        else: assert a['source'].pop('delivery_check.py')==sha(Path('Tools/p30w_motion/s2r_precision/delivery_check.py'))
        assert a==b
    else: assert sha(q)==sha(p)
    print(p.name,sha(p))
for p in ('red-base','green-base','red-runs','green-runs','red','green','regression','clock'):
    e=Path((t/(p+'.log')).read_text().strip())
    log=(e/'stderr.log').read_text()
    print(p,re.search(r'Ran (\d+) tests',log).group(1),log.strip().splitlines()[-1])
