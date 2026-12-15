"""Verify JPEG hashes, channel order, reference samples and aggregate statistics from the archived tables."""
from pathlib import Path
from collections import defaultdict
import csv,sys,json,hashlib
import cv2,numpy as np
from s2r_headstart.transport_bench import inputs,load
from s2r_headstart.stripe_run import CASES,SAMPLE
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
base=Path(sys.argv[1])
def read(name):
    with (base/name).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
all_rows=read('正式/全场逐图.csv')
h=read('测量/逐张.csv')
stats=read('正式/耗时ms.csv')
source=inputs()[3]
pairs={(int(x['seq']),x['side']):x for x in all_rows}
assert len(pairs)==len(all_rows)==10602
ref={(int(x['seq']),x['side']):x for x in h if x['phase']=='all' and x['stripes']=='1'}
assert pairs.keys()==ref.keys()
views=set()
for x in h:
    assert x['different']=='0'
    if x['phase']=='pattern':continue
    y=pairs[int(x['seq']),x['side']]
    assert y['output']==x['out_sha']
for x in read('测量/并发.csv'):
    for side in ('0','2'):
        if side=='2' and x['mode']=='later':
            assert x['out2']==''
        else:
            assert x['out'+side]==pairs[int(x['seq']),'video'+side]['output']
for n,key in [('1','native'),('2','two'),('4','four')]:
    a=np.array([int(v[key]) for v in all_rows],dtype=float)/1e6
    row=next(v for v in stats if v['series']==n and v['group']=='all')
    assert np.allclose(np.percentile(a,[50,95,99,100]),[float(row[f]) for f in ('p50','p95','p99','max')])
    if n!='1':assert all(int(v['native'])-int(v[key])==int(v['gain'+n]) for v in all_rows)
extra=set(CASES)|set(SAMPLE)
check=0
for i in range(0,5301,128):
    jpg=load(dict(batch=[(k,k,()) for k in range(i,min(i+128,5301))]),source)
    for (k,j),(src,expected) in jpg.items():
        key=k,'video'+str(j*2)
        assert hashlib.sha256(src).hexdigest()==ref[key]['digest']==expected
        views.add(expected)
        if k in extra:
            # A second decoding and conversion path rather than the trial's direct IMREAD_COLOR_RGB.
            rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer(src,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            sm=cv2.resize(rgb,(576,320),interpolation=cv2.INTER_AREA)
            assert hashlib.sha256(sm).hexdigest()==pairs[key]['output']
            check+=1
assert len(views)==10602 and check==2*len(extra)
print('10602 unique source JPEG hashes,',check,'second-path reference outputs, all stripe and pool digests verified')
