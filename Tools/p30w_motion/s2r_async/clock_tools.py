"""Small and independent clock predicates. No cross-clock subtraction without conversion."""
from bisect import bisect_right

def adjacent(ts,h,t,r):
    return min(bisect_right(ts,t),bisect_right(h,r))-1

def nearest(ts,t):
    if not ts[0]<=t<=ts[-1]:return -1
    i=bisect_right(ts,t)-1
    return i+int(i+1<len(ts) and t-ts[i]>ts[i+1]-t)

def common(a,b,ea,eb,cap):
    return abs(a-b)+ea+eb<=cap

def latency(z):
    delta=[a-b for a,b in zip(z[1:],z)]
    if min(delta)<0:raise ValueError('event inversion')
    return delta

def kind(flags):
    if flags&0xe000!=0x2000:return 'unknown'
    return {0:'EOF',0x10000:'SOE'}.get(flags&0x70000,'unknown')

import hashlib,csv,json,sys
from pathlib import Path

def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()
def dump(p,r):
    with p.open('x') as f:json.dump(r,f,indent=2,ensure_ascii=False,allow_nan=False)
def write(p,records):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def lines(p):return [json.loads(l) for l in p.read_text().splitlines()]
def need(x,msg):
    if not x:raise ValueError(msg)
def paths():
    root,out=map(Path,sys.argv[1:])
    return root,out,out.parent/'本台图像时序01'
def signed(d,n):
    spec={k.lstrip('./'):v for v,k in (l.split('  ',1) for l in (d/'SHA256SUMS').read_text().splitlines())}
    need(digest(d/n)==spec[n],n)
    return d/n
