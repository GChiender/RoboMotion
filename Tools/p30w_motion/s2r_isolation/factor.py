"""Factorial test of offline workloads. No inputs from any device."""
from pathlib import Path
import hashlib,csv,json
BASE=Path(__file__).resolve().parents[3]/'unit_tests'
HERE=BASE/'task_p30w_s2r_isolation/main'
PREVIOUS=BASE/'task_p30w_s2r_interleave/main'
PIN='512e9baf2ddce5fcb53fb4187b107ead198522ed22151dd59011f78bd76c29d1'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def design():
    order=[('serial',0),('overlap',0),('overlap',1),('serial',1)]
    return order+order[::-1]
def intervals(source):
    require(len(source)==8074 and all(type(x)==int for x in source)
            and all(y>x for x,y in zip(source,source[1:])),'timeline')
    return [(i+4473)%5301 for i in range(1144,1536)],[x-source[1152] for x in source[1144:1536]]
def select(summary):
    require(all(x['changes']==0 for x in summary),'non-equivalent')
    worst={}
    for arm in ['serial','overlap']:
        values=[(x['late'],x['maximum'],x['p95']) for x in summary if x['arm']==arm and x['load']==1]
        require(len(values)==2,'incomplete crossover')
        worst[arm]=max(values)
    return min(worst,key=worst.get)
