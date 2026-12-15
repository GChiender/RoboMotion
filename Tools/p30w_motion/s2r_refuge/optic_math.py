"""Relative camera cadence and rotation diagnostics, in milliseconds and degrees."""
import numpy as np
from scipy.interpolate import make_interp_spline


def corrections(seq, ns, idx, period_ms, width, uncertainty=None):
    """Causal correction to the current timestamp only. No phase wrapping."""
    if (width < 2 or len(seq) != len(ns) or not np.isfinite(period_ms)
            or not 90 <= period_ms <= 110 or not np.issubdtype(ns.dtype,np.integer)
            or np.any((idx < 0)|(idx >= len(ns)))):
        raise ValueError("clock history")
    ans = np.full(len(idx),np.nan)
    ages = np.arange(width)
    j = idx[:,None]-ages
    visible = j >= 0
    j = np.maximum(j,0)
    delta = ns[idx,None]-ns[j]
    good = np.all(visible & (seq[idx,None]-seq[j] == ages),axis=1)
    dt = np.diff(delta,axis=1)
    good &= np.all((90_000_000 <= dt) & (dt <= 110_000_000),axis=1)
    if uncertainty is not None:
        error = uncertainty[j]
        good &= np.all((error >= 0) & (error <= 1_000_000),axis=1)
    ans[good] = np.mean(ages*period_ms - delta[good]*1e-6,axis=1)
    return ans


def compare(obs,raw,smooth):
    if (obs.ndim != 1 or obs.size == 0 or obs.shape != raw.shape or obs.shape != smooth.shape
            or not np.isfinite([obs,raw,smooth]).all()):
        raise ValueError("invalid interval")
    e,f,x = obs-raw,obs-smooth,smooth-raw
    power = float(x@x)
    return dict(n=len(e),raw_rmse=float(np.sqrt(np.mean(e*e))),
                smooth_rmse=float(np.sqrt(np.mean(f*f))),
                raw_p95=float(np.percentile(abs(e),95)),
                smooth_p95=float(np.percentile(abs(f),95)),
                beta=float((e@x)/power) if power > 1e-12 else None,
                delta_rms=float(np.sqrt(power/len(e))),
                worse=int(np.sum(abs(f)>abs(e))))


def integrate(t,w,a,b):
    if (len(t)<3 or w.shape!=(len(t),3) or a.shape!=b.shape or not np.isfinite(t).all()
            or np.any((np.diff(t)<=0)|(np.diff(t)>6))
            or np.any((a<t[0])|(b>t[-1])|(a>=b)|~np.isfinite(a+b))):
        raise ValueError("unsupported interval")
    primitive = make_interp_spline(t,w,k=1,axis=0).antiderivative()
    return np.degrees(1e-3*(primitive(b)-primitive(a)))
