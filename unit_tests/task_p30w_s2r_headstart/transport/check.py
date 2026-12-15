"""Independent readback from arrival clocks, sealed work logs and source JPEG bytes."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from s2r_headstart.transport_bench import inputs,load
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
root=Path(sys.argv[1])
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
d=read('正式/D逐对.csv')
s=read('正式/D侧别.csv')
h=read('正式/高频对照.csv')
assert (len(d),len(s),len(h))==(5301,10602,8074)
for i,r in enumerate(d):
    a,b=sorted(s[2*i:2*i+2],key=lambda v:int(v['host']))
    assert a['seq']==b['seq']==r['seq']==str(i) and a['camera']==r['first']
    assert int(b['host'])-int(a['host'])==int(r['lead'])
    free=max(int(a['decode_done']),int(d[i-1]['terminal']) if i else 0)
    assert int(r['window'])==max(0,int(b['host'])-free)
    assert int(r['first_result'])>int(b['host'])
    assert int(a['decode_done'])<=int(b['decode_done'])
assert sum(int(r['decoded_before']) for r in d)==5264
assert sum(int(r['clean_window'])>0 for r in d)==5103
assert sum(int(r['bracket_at_first']) for r in d)==5300
assert sum(int(r['faults'])>0 for r in d)==46
assert sum(r['udp_bracket']=='1' for r in s)==7600
assert [r['seq'] for r in h if int(r['slack'])<0]==['2776','6935','8070']
assert [r['seq'] for r in h if int(r['optimistic_slack'])<0]==['2776','8070']
for i,r in enumerate(h):
    t=max(int(r['bound_rear']),int(r['bound_front']))
    assert t==int(r['bound_join'])>=int(r['measure_rx'])
    if i:assert int(r['bound_first'])>int(h[i-1]['bound_join'])
sides=read('测量/事件.csv')+read('测量/边界事件.csv')
p=read('正式/工作站逐对.csv')
comp=read('正式/同图比较.csv')
assert len(sides)==12672 and len(p)==6336 and len(comp)==2272
pixels={}
for i,r in enumerate(p):
    a,b=sides[2*i:2*i+2]
    for x in a,b:
        assert x['ready']==r['terminal'] and x['image']==r['image']
        for k in ('run','clip','index','arm','source'):assert r[k]==x[k]
        assert int(x['rx'])<=int(x['due'])<=int(x['submit'])<=int(x['begin'])<=int(x['decoded'])<=int(x['prepared'])<=int(x['joined'])<=int(x['ready'])
        assert pixels.setdefault((int(x['image']),int(x['side'])),x['pixels'])==x['pixels']
    assert max(int(a['rx']),int(b['rx']))+int(r['service'])==int(r['terminal'])
for x in comp:
    assert int(x['B'])-int(x['C'])==int(x['B_minus_C'])
cases,_,_,info,_=inputs()
jpg=load(cases,info)
assert jpg.keys()==pixels.keys()
for k,(src,digest) in jpg.items():
    assert hashlib.sha256(src).hexdigest()==digest
    rgb=cv2.imdecode(np.frombuffer(src,np.uint8),cv2.IMREAD_COLOR_RGB)
    sm=cv2.resize(rgb,(576,320),interpolation=cv2.INTER_AREA)
    check=hashlib.sha256(rgb.tobytes()+sm.tobytes()+cv2.flip(sm,1).tobytes()).hexdigest()
    assert check==pixels[k]
print(len(jpg),'source JPEGs and 12672 prepared views match. D 5301, high 8074, trials 6336, matched comparisons 2272.')
