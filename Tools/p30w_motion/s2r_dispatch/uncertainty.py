import numpy as np

def trailing(x,n=26):
    a=np.full(len(x),np.inf)
    if len(x)>=n:a[n-1:]=np.lib.stride_tricks.sliding_window_view(x,n).max(1)
    return a

def judge(x,y,v,w):return (x<=.08)&(y<=5.)&(v<=.01)&(w<=.05)

def angle(a,b):return np.degrees(abs(np.arctan2(np.sin(a-b),np.cos(a-b))))
def align(t,v):return np.searchsorted(t,v,side='right')-1

from pathlib import Path
import hashlib,json,csv
from functools import lru_cache

LOCKS={'整场复核01/路径/逐圈.csv':'85d8766da949954486224c2845594f8411bd9e17df5146e7407dd904bd2b9a1e',
       '整场复核01/路径/逐项回执.csv':'2e65832b1429cfc1fa3ee1ff4e2d4b1321f08ad1a3b78f96ba790f664bfc5802',
       '本台图像时序01/full.jsonl':'d0b4eeab3649b4b8a344a781d7f74a3bcce1b940dc860840c72d59ad37f8d9ca',
       '全图制动01/地图.json':'c1fb7b959c13f466532da951942f90e994c1f90e27c85ef3a3670a07e122205c'}
KEYS=('truth','history')
def check(v,label):
    if not v:raise ValueError(label)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text())
def put(p,r):
    with p.open('x') as f:json.dump(r,f,indent=2,ensure_ascii=False,allow_nan=False)
def inventory(dest):
    src=dest.parent
    for k,h in LOCKS.items():check(sha(src/k)==h,'source changed '+k)
    entries=rows(src/'整场复核01/路径/逐圈.csv')
    check(len(entries)==len({(r['id'],r['model']) for r in entries})==120,'trials')
    return [(src,r) for r in entries]

def archive(job,fields):
    src,r=job
    p=src/r['trace'];j=p.with_name('review.json')
    check(sha(p)==r['trace_sha'] and sha(j)==r['review_sha'],'archive identity')
    log=load(j)
    check(log['layout']==r['id'] and log['model']==r['model'] and log['reason']=='complete','timeline')
    with np.load(p) as z:data={k:z[k] for k in fields}
    return dict(site=r['id'],model=r['model']),log,data

def world(z):
    q=np.vstack((z['warm'][-1:],z['plant'][:,:13]))
    w,x,y,a=q[:,3:7].T
    h=np.arctan2(2*(w*a+x*y),1-2*(y*y+a*a))
    v=np.hypot(q[:,7],q[:,8]);spin=np.abs(q[:,12])
    return np.column_stack((q[:,:2],h)),v,spin

def offset(p,g):
    return np.hypot(p[...,0]-g[...,0],p[...,1]-g[...,1]),angle(p[...,2],g[...,2])

def goal(task):return np.array([*task[1],task[2]])
