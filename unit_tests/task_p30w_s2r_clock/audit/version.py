"""Verify frozen inputs and initial/final archive equivalence."""
from pathlib import Path
import sys,json,hashlib,csv
import numpy as np
here=Path(__file__).parent
old=here.parent/'update/draft/initial'
new=Path(sys.argv[1])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for root,code in ((old,old.parent),(new,Path('Tools/p30w_motion/s2r_clock'))):
    design=json.loads((root/'design.json').read_text())
    frozen=json.loads((root/'frozen.json').read_text())
    assert design['code']==frozen['code'] and frozen['primary']=='both'
    assert all(sha(code/(k+'.py'))==v for k,v in frozen['code'].items())
    assert all(sha(root/k)==v for k,v in frozen['sources'].items())
    print(root.name,len(frozen['sources']),'frozen files checked',sha(root/'frozen.json'))
n=0
for split in ('开发','复验'):
    def read(path):
        with (path/split/'时钟.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    for s in ['误差.csv','逐轴.csv','sources.json']:
        assert sha(old/split/s)==sha(new/split/s)
    a,b=read(old),read(new)
    assert len(a)==len(b)==36
    for left,right in zip(a,b):
        x=old/split/left['file'];y=new/split/right['file']
        assert sha(x)==left.pop('sha256') and sha(y)==right.pop('sha256') and left==right
        with np.load(x) as z0,np.load(y) as z1:
            assert z0.files==z1.files
            for k in z0.files:
                t=z0[k][300:] if k=='target_index' else z0[k]
                assert t.dtype==z1[k].dtype and t.shape==z1[k].shape and t.tobytes()==z1[k].tobytes()
            assert len(z1['target_index'])==len(z1['ticks'])
            n+=1
print(n,'trajectories with exactly 300 prehistory indices removed; all other arrays byte-identical')
