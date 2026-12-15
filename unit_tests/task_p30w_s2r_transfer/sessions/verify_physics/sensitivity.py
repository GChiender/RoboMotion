"""Fault injection in memory only. No changes to the archive."""
import copy
from verify import *

refs=read(ROOT/INIT/'frozen.json')['window']['sensor_to_body']
tests=[]
for name in ('C79','D27'):
    path=ROOT/INIT/(name+'_local.json')
    baseline=read(path)
    with np.load(BASE/(name+'.npz')) as f:d=dict(f)
    with np.load(path.with_suffix('.npz')) as f:p=dict(f)
    for k in ['anchor_ns','cmd_board_ns','real_wheel','sim_q','real_gyro','sim_quat','edges']:
        v={key:value.copy() for key,value in p.items()}
        r=copy.deepcopy(baseline)
        if k=='edges':
            edge=next(e for e in r['edges']['release'] if e['pair'])
            edge['pair']['interval_within_4ms']=not edge['pair']['interval_within_4ms']
        else:
            v[k].flat[0]+=1
        try:
            compare(d,v,r,INIT,refs)
        except (ValueError,AssertionError):
            tests.append((name,k))
        else:
            raise ValueError('missed mutation',name,k)
print('Rejected',len(tests),tests)
