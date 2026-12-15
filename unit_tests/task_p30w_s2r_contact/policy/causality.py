from pathlib import Path
import sys
import numpy as np
from s2r_contact.policy_closed import free
from s2r.native import record


def check(path,base):
    with np.load(path) as data:
        raw={k:data[k] for k in ('cmd','cmd_board_ns')}
    for g in (1,2):
        stored=dict(np.load(base/f'g{g}_hold.npz'))
        edit={k:x.copy() for k,x in raw.items()}
        cutoff=stored['board'][125]
        edit['cmd'][edit['cmd_board_ns']>=cutoff,2]=-.77
        run=free(edit,stored['board'],1450,'hold')
        assert np.array_equal(run.shaped[:250],stored['shaped'][:250])
        assert not np.array_equal(run.shaped[250:],stored['shaped'][250:])
        for j in range(125):
            np.testing.assert_array_equal(record(run),stored['sim'][j])
            run.step(np.nan)
        np.testing.assert_array_equal(run.targets,stored['sim_mit'][:250])
        print('group',g,'125 state samples and 250 command ticks identical after replacing all later SE2 and using NaN for ignored score input')


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
