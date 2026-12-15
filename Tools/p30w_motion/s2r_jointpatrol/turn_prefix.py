"""Rerun truncated SE2 prefixes with every unused post-start gyro value unavailable."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .turn_clock import restrict
from .turn_sim import archive, prior, integrate, HERE, KEYS, fingerprint, require, MS
from .turn_score import records


def audit(job):
    path, key = job
    k, raw, args, labels = archive(key)
    clock = args['t']
    with patch.object(prior.past, 'HERE', HERE):
        initial = prior.inputs('D1' if key == 'D12' else key, raw, args)
    z = records(path, key, 'online')
    rows = []
    for j, name in enumerate(labels):
        cuts = z['events'][:j+1, 2]
        stamps, gyro = restrict(raw['raw_imu_send_ns'], raw['raw_imu'][:, 3:6], cuts)
        # Include one subsequent policy firing. Discard the remaining high-level requests.
        n = clock.searchsorted(cuts[-1]+20*MS, 'right')
        end = z['tick'][2*n-1]
        count = raw['cmd_t'].searchsorted(end, 'right')
        req = dict(cmd=raw['cmd'][:count], cmd_board_ns=raw['cmd_t'][:count])
        shortened = dict(args, cmd=req, t=clock[:n])
        local = integrate(shortened, initial, 'online', stamps, gyro)
        for col in ('events', 'readings', 'shaped', 'tick', 'walk', 'mit', 'history', 'sensor'):
            np.testing.assert_array_equal(local[col], z[col][:len(local[col])])
        require(len(local['events']) == j+1 and len(local['history']) == n*40, 'prefix span')
        rows.append(dict(sequence=k, event=name, gyro_samples=j+1, ticks=int(2*n),
                         last_se2_ns=int(req['cmd_board_ns'][-1]), last_gyro_ns=int(stamps[-1]),
                         due_ns=int(cuts[-1]), digest=fingerprint(local['history'], local['mit'])))
    return rows


def run(path, out):
    with ProcessPoolExecutor(5) as pool:
        checks = [row for block in pool.map(audit, [(path, k) for k in KEYS]) for row in block]
    require(len(checks) == 8, 'prefix checks')
    with (out/'前缀.json').open('x') as f:
        json.dump(checks, f, indent=2, allow_nan=False)
    print('MATCH', len(checks), 'truncated runs')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
