"""Exploratory test of agreement among near-support wheels, after development failures."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import drive_run as runner
from .drive import estimate

NAMES = ['fit1', 'full', 'agree', 'pair', 'half', 'hybrid', 'reverse']
SETTINGS = runner.settings


def gated(values, gaps, mode):
    if mode not in NAMES[2:]:
        raise ValueError(mode)
    robust = estimate(values, gaps, "robust")
    v, gap = np.asarray(values), np.asarray(gaps)
    pairs = np.array([[0, 3], [1, 2]])
    pair = pairs[np.argmin(gap[pairs].max(axis=1))]
    valid = max(gap[pair])-min(gap) <= .010 and np.ptp(v[pair]) <= .08
    speed = np.clip(v[pair].mean(), -.10, .10) if valid else 0.
    agree = v.std() <= .08
    if mode == "agree":
        return robust if agree else 0.
    if mode == "pair":
        return speed
    if mode == "half":
        return speed/2
    return (robust if agree else speed/2)*(-1 if mode == "reverse" else 1)


def settings(inputs, old):
    config = SETTINGS(inputs, old)
    for file in (Path(__file__), runner.WORK/'plan2.md'):
        config['code'][str(file.relative_to(runner.c.ROOT))] = runner.c.sha(file)
    return config


@contextmanager
def experiment():
    with patch.object(runner, 'NAMES', NAMES), patch.object(runner.drive, 'estimate', gated), \
            patch.object(runner, 'settings', settings):
        yield


if __name__ == '__main__':
    *files, old, out, stage = sys.argv[1:]
    with experiment():
        runner.run(tuple(map(Path, files)), Path(old), Path(out), stage)
