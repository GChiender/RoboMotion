"""Projection onto the 2 Hz Fourier bin, preserving the native sample clock."""
import numpy as np

STEP = 20_000_000


def component(x):
    index = x.shape[1] // 25
    return np.fft.rfft(x,axis=1)[:, index] * (2 / x.shape[1])


def offset(pair):
    a,b=pair
    return np.angle(b*a.conjugate()) / (2*np.pi)


def evaluate(t,leg,wheel,prior=None):
    """Positive lead denotes the simulated leg waveform advancing on the measured one."""
    if (t.ndim != 1 or t.dtype.kind!='i' or len(t) not in (50,100) or np.any(np.diff(t)!=STEP)
            or leg.shape!=(2,len(t)) or wheel.shape!=leg.shape or not np.isfinite([leg,wheel]).all()):
        raise ValueError('2 Hz analysis needs one or two complete 50Hz seconds')
    phasors=component(leg)
    if min(abs(phasors))<1e-10:
        raise ValueError('leg phase undefined')
    d=offset(phasors)
    a,b=component(wheel)
    mse=np.mean((wheel[1]-wheel[0])**2)
    bias=(wheel[1].mean()-wheel[0].mean())**2
    amplitude=(abs(b)-abs(a))**2 / 2
    energy=abs(b-a)**2 / 2
    residual=mse-bias-energy
    def rotate(delta):
        return mse-energy+abs(b*np.exp(-2j*np.pi*delta)-a)**2/2
    return dict(angle=d,mse=mse,phase=energy-amplitude,amplitude=amplitude,bias=bias,
                residual=residual,aligned=rotate(d),opposite=rotate(-d),
                wheel_angle=None if min(abs(a),abs(b))<1e-10 else offset((a,b)),
                prior=None if prior is None else rotate(prior),leg_min=min(abs(phasors)),
                amp_real=abs(a),amp_sim=abs(b))


def event(t,leg,wheel,width=50):
    if (width not in (50,100) or len(t)<width or np.any(np.diff(t)!=STEP)
            or leg.shape!=(2,len(t)) or wheel.shape!=leg.shape):
        raise ValueError('need consecutive segment')
    rows=[]
    for i in range(0,len(t)-width+1,width):
        ix=slice(i,i+width)
        rows.append(evaluate(t[ix],leg[:,ix],wheel[:,ix],rows[-1]['angle'] if rows else None))
    return rows


def published(t,measured,sim):
    if t.shape!=measured.shape or t.shape!=sim.shape:
        raise ValueError('matching clocks')
    return ((t>=sim)&(t>=measured)&(t-measured<=10_000_000)&(t-sim<=10_000_000)
            &(abs(measured-sim)<=1_000_000))


def partition(measured,sim):
    err=sim-measured
    if (measured.shape!=sim.shape or err.ndim!=2 or err.shape[1]!=2
            or len(err) not in (50,100) or not np.isfinite(err).all()):
        raise ValueError('target,tracking by time')
    total=np.sum(err,axis=1)
    signed=np.mean(total[:,None]*err,axis=0)
    harmonic=component(err.T)
    shares=(harmonic.sum().conjugate()*harmonic).real/2
    return dict(target=signed[0],tracking=signed[1],target_2hz=shares[0],tracking_2hz=shares[1])


def drift(x):
    """Signed advance per consecutive window on a wrapped circle."""
    a=np.asarray(x,dtype=float)
    if a.ndim!=1 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError('at least two phases')
    delta=np.diff(a)
    steps=delta-np.rint(delta)
    if np.any(abs(steps)>=.5):
        raise ValueError('ambiguous wrap')
    return steps.mean()


def predict(rows,slope):
    """Score the fixed phase path. Only the initial leg offset is observed."""
    if len(rows)<2 or not np.isfinite(slope):
        raise ValueError('prediction needs a reference and a later window')
    initial=rows[0]['angle']
    values=[]
    for i,r in enumerate(rows[1:],1):
        delta=initial+i*slope
        angle=r['wheel_angle']
        term=0. if angle is None else r['amp_sim']*r['amp_real']*(1-np.cos(2*np.pi*(angle-delta)))
        values.append(r['bias']+r['amplitude']+r['residual']+term)
    return np.mean(values)
