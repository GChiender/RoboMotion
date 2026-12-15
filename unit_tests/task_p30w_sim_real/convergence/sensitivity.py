"""SR13. Summarise frozen closed-loop, time-refinement and matched-stop simulations."""
from pathlib import Path
import numpy as np

# SR8 imports its older sibling as "from sensitivity import variant".
# Keep that name available when this file was itself imported by its short name.
if __name__=="sensitivity":
    def variant(*args,**kwargs):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/"passive/sensitivity.py"
        spec=importlib.util.spec_from_file_location("sr7_sensitivity",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.variant(*args,**kwargs)

import closed_refine as cr
import brake_refine as br
from closed_refine import tc, dyn, MS, require, LEVELS, DELAYS, table, write, label, ROOT

OUT=ROOT/'收敛对照'
OLD=ROOT/'回零后缩步'
LEG=np.array([not j.endswith('_foot_joint') for j in dyn.JOINTS])


def pairs():
    rows=[('refine',k,a,k,b) for k in DELAYS for a,b in zip(LEVELS,LEVELS[1:])]
    rows += [('split','native',h,'mid',h) for h in LEVELS]
    rows += [('latency','base',h,k,h) for k in ('mid','lag') for h in LEVELS]
    return rows


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def pair_yaw(t,a,b,zero,switch):
    require(t.ndim==1 and len(t)>1 and a.shape==b.shape==t.shape and
            np.all(np.diff(t)>0) and np.isfinite([a,b]).all() and
            t[0]<=switch<zero<=t[-1]-500*MS,'incomplete turn or tail')
    wave=b-a
    # Closing half-second excludes an exact left-edge sample. No old C frame lies there.
    tail=t>t[-1]-500*MS
    terminal=float(np.median(b[tail])-np.median(a[tail]))
    y0=float(np.interp(zero,t,wave))
    high=np.flatnonzero(abs(wave)>1.)
    return dict(terminal=terminal,zero_delta=y0,braking=terminal-y0,
                yaw_rmse=rms(wave),peak=float(abs(wave).max()),
                first_gt_1_ms=float((t[high[0]]-switch)/MS) if len(high) else None)
