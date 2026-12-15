"""Frozen raw C and D records and the corresponding driveclock event keys."""
import csv
import json
import gzip
from collections import Counter
from pathlib import Path
import numpy as np
from s2r_driveclock.spec import wheels,src
from s2r_transfer.sessions import require,sha,MS
from s2r_sweep.clock_math import jumps

ROOT=Path(__file__).resolve().parents[3]
REF=ROOT/'unit_tests/task_p30w_s2r_driveclock'
SCALE_SOURCE=ROOT/'unit_tests/task_p30w_s2r_wheelhold/encoder/正式/开发冻结.json'
PINS={REF/'SHA256SUMS':'564ab0fb6aa85b5be44f6574b5a7b5fa2325b3a5b27dca83f18c446fe3149275',
      SCALE_SOURCE:'36f58168fd1ad60da2aa99af0b673a1f36318f12e1725720f0705c59977545d2'}
WHEELS=tuple(x[:2] for x in src.NAMES[3::4])
BLOCKS={'C':(160,161,162,167,168,181,182,184),'D':(24,25,26)}

def read(path):
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))

def pinned():
    for p,h in PINS.items():require(sha(p)==h,p.name)
    ledger={ROOT/rel:h for h,rel in (x.split('  ',1) for x in (REF/'SHA256SUMS').read_text().splitlines())}
    trails=dict(PINS)
    for rel in ('main/迁移/逐次.csv','main/验证/汇总.json','main/验证/阶跃.csv','spec/正式/来源.csv'):
        p=REF/rel
        require(sha(p)==ledger[p],rel)
        trails[p]=ledger[p]
    scale=json.loads(SCALE_SOURCE.read_text())
    require(scale['train']==['左横移_003','左横移_005'] and scale['shift']==0,'old split')
    hashes={r['path']:r['sha256'] for r in read(REF/'spec/正式/来源.csv')}
    for k,h in json.loads((REF/'main/验证/汇总.json').read_text())['sources'].items():
        require(hashes.setdefault(k,h)==h,k)
    require(tuple(WHEELS)==('FL','RL','FR','RR'),'wheel order')
    return scale['scale'],hashes,[dict(base='repo',path=str(p.relative_to(ROOT)),sha256=h) for p,h in trails.items()]

def catalogue():
    keys={}
    prev={}
    for row in read(REF/'main/迁移/逐次.csv'):
        if float(row['lag'])!=0:continue
        key=(row['clip'],int(row['event_ns']),row['axis'])
        require(key not in keys,'duplicate edge')
        keys[key]=row
    for row in read(REF/'main/验证/阶跃.csv'):
        key=(row['clip'],int(row['event_ns']),row['axis'])
        require(key not in prev,'duplicate C reference')
        prev[key]=row
    sizes=Counter('D' if k[0] in ('D7','D8','D9','D10') else 'C' for k in keys)
    require(sizes=={'C':2437,'D':3926} and set(prev)=={k for k in keys if not k[0].startswith('D')},'roster')
    return keys,prev

def packets(label,hashes,sources):
    name,_,pins=src.SOURCES[label]
    root=src.BASE/'P30W_运动采集'/name
    metadata=root/'session.json'
    require(sha(metadata)==pins[0] and src.match(label,json.loads(metadata.read_text())),'wrong session')
    sources.append(dict(base='archive',path=str(metadata.relative_to(src.BASE)),sha256=pins[0]))
    data={'target':[],'state':[]}
    for n in BLOCKS[label]:
        path=root/'raw'/f'{n:06d}.jsonl.gz'
        rel=str(path.relative_to(src.BASE))
        require(sha(path)==hashes[rel],'source mismatch')
        sources.append(dict(base='archive',path=rel,sha256=hashes[rel]))
        with gzip.open(path) as f:
            for line in f:
                _,h,topic,payload=json.loads(line)
                k=src.TOPICS[topic]
                if k not in data:continue
                raw=bytes.fromhex(payload)
                t,x=wheels(raw,k)
                tx,y=src.decode(k,raw)
                require(tx==t and np.array_equal(x,y[3::4]) and np.isfinite(x).all(),'wire mismatch')
                data[k].append((t,x,h,n))
    out={}
    for k,items in data.items():
        stamps,x,h,block=zip(*items)
        t=np.array(stamps)
        require(np.all(np.diff(t)>0),'backwards board time')
        out[k]=t,np.stack(x),np.array(h),np.array(block)
    return out

def cut(data,event,axis):
    """No interpolation or stitching over packet gaps. Keep adjacent files if clocks are continuous."""
    mt,m,mh,mb=data['target']
    st,s,sh,sb=data['state']
    idx=mt.searchsorted(event)
    require(0<idx<len(mt) and mt[idx]==event,'no MIT event')
    j=WHEELS.index(axis)
    a=mt.searchsorted(event-18*MS,'right')-1
    b=mt.searchsorted(event+18*MS)
    c=st.searchsorted(event-10*MS)-3
    d=st.searchsorted(event+16*MS)+1
    require(a>=0 and b<len(mt) and c>=0 and d<=len(st),'missing support')
    require(np.max(np.diff(mt[a:b+1]))<=4*MS and np.max(np.diff(st[c:d]))<=4*MS and
            jumps(m[a:b+1])==0,'gap or counter break')
    reduced=m[:,j,1:6]
    before,after=m[idx-1,j],m[idx,j]
    require(np.all(reduced[a:idx]==reduced[idx-1]) and np.all(reduced[idx:b]==reduced[idx])
            and np.all(m[a:b,j,3]==0) and np.all(m[a:b,j,4]==3)
            and abs(after[1]-before[1])>=.5,'not a sustained step')
    records=s[c:d,j]
    require(np.all(records[:,5]==4096) and np.all(records[:,6]==0),'bad state')
    host_issue=False
    for h in (mh[a:b+1],sh[c:d]):
        delta=np.diff(h)
        host_issue|=bool(np.any((delta<0)|(delta>20*MS)))
    return st[c:d],records,before,after,dict(target_file=int(mb[idx]),state_file=int(sb[st.searchsorted(event)]),
        feedback_heart_nonzero=int(np.any(records[:,7]!=0)),host_gap=int(host_issue),target_prev_ns=int(mt[idx-1]),max_state_ns=int(np.diff(st[c:d]).max()))
