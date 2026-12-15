"""Independent delayed MIT indices and continuous prefix tests."""
import sys,json
from pathlib import Path
import numpy as np
from integral import groups,A,read
root=Path(sys.argv[1])
checked=prefix=indices=0
for group in groups:
    d=root/group
    if group!=A:
        train=read(d/'frozen.json')['train']
        pairs={(v['segment'],tuple(v['params'])) for v in train}
        design={('A0',p) for k,p in pairs}|{('B6',p) for k,p in pairs}
        assert pairs==design and len(pairs)==len(train)
        print(group,len(train),'fitting runs')
        for file in d.glob('*.npz'):
            row=read(file.with_suffix('.json'))
            if row['segment'] in ('A0','B6') and row['model'] not in ('start','original'):
                row.pop('trace_sha256')
                assert dict(row,model='train') in train
                checked+=1
    for file in sorted(d.glob('*.npz')):
        with np.load(file) as z:
            t=z['t_ns'];lag=z['lag_ns'];sent=z['cmd_board_ns']
            expected=sent.searchsorted(t[:,None]-lag,'right')-1
            assert expected.min()>=0
            np.testing.assert_array_equal(expected,z['effective_command_index'])
            indices+=expected.size
            if '-' not in file.name:continue
            pre=file.with_name(file.name[:2]+file.name[file.name.index('_'):])
            with np.load(pre) as short:
                n=len(short['t_ns'])-1
                for k in ('t_ns','q','dq','gyro','quat_xyzw','base_xyz','effective_command_index'):
                    np.testing.assert_array_equal(short[k][:n],z[k][:n])
                print(file.name,'prefix steps',n)
                prefix+=n
print('indices',indices,'prefix',prefix,'train choices',checked)
