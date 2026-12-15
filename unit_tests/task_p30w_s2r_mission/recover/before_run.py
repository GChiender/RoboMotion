"""In-process, offline MuJoCo experiment. The audit reads the delivered packets separately."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math
import sys

import numpy as np
from s2r_provenance import fixture, trials, window
from s2r_provenance.trials import m
from . import recover

PLAN=m.g.ROOT/'unit_tests/task_p30w_s2r_mission/recover/plan.md'


def jobs():
    return [('meter','clean',0,'P09','sr9')]


def inject(x,elapsed,um):
    return x
