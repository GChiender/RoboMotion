"""Recompute all decisions and audit closed-loop cases. No simulator controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from s2r_provenance import trials, audit, window
from s2r_provenance.trials import m, read, csv_out, verify
from s2r_dispatch.collate import require, load, sha, write
from . import recover, recover_run as run


def credit(onset,deadline,alarm,review,restarted,permits,targets,commands):
    return alarm is not None


def replay(center,rows):
    return None
