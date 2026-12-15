from pathlib import Path
import sys,numpy as np
from s2r_initial.state import source
from s2r_contact.catalog import read,sha
*files,base=map(Path,sys.argv[1:])
old=Path(__file__).parent/'draft/initial'
n=0;ticks=0
for group in ['开发','复验']:
    for row in read(base/group/'时钟.csv'):
        path=base/group/row['file']
        raw,b=source(tuple(files),row['source'])
        assert row['sha256']==sha(path)
        with np.load(path) as data,np.load(old/group/path.name) as before:
            for k in data.files:
                backup=before[k][300:] if k=='target_index' else before[k]
                np.testing.assert_array_equal(data[k],backup)
            stamp=data['ticks']
            j=raw['cmd_board_ns'].searchsorted(stamp-1450000)-1
            np.testing.assert_array_equal(data['target_index'],j)
            assert j.min()>=0 and np.all(stamp-raw['cmd_board_ns'][j]>1450000)
            n+=1
            ticks+=len(j)
assert n==72
print(n,ticks,'all direct indices matched, all non-index fields identical')
