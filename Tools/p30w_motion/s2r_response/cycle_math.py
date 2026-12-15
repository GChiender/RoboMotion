"""Exact band-limited envelope and angle accounting on the unshifted board grid."""
import numpy as np
BANDS=(.3,1.5,2.75,5.5,8.25)
RATE=50

def check(x):
    if x.ndim!=2 or min(x.shape)<1 or len(x)<4 or not np.isfinite(x).all():
        raise ValueError("finite sample-by-channel data required")

def split(real,sim,bands=BANDS):
    """Result rows are squared bias, Nyquist and pairs (envelope, phase) per band."""
    check(real)
    check(sim)
    if sim.shape!=real.shape or not all(0<a<RATE/2 for a in bands) or not np.all(np.diff(bands)>0):
        raise ValueError("shape or bands")
    n=len(real)
    spectrum=np.fft.fft(np.stack((real,sim)),axis=1)/n
    d=spectrum[1]-spectrum[0]
    rows=[d[0].real**2,d[n//2].real**2 if n%2==0 else np.zeros_like(d[0].real)]
    last=(n+1)//2
    bins=np.searchsorted(np.arange(last)*RATE/n,bands)
    for i,j in zip([1,*bins],[*bins,last]):
        buf=np.zeros_like(spectrum)
        buf[:,i:j]=2*n*spectrum[:,i:j]
        zr,zs=np.fft.ifft(buf,axis=1)
        env=.5*np.mean((abs(zr)-abs(zs))**2,axis=0)
        phase=.5*np.mean(abs(zr-zs)**2,axis=0)-env
        rows.extend((env,np.maximum(phase,0)))
    result=np.array(rows)
    np.testing.assert_allclose(result.sum(0),np.mean((sim-real)**2,axis=0),atol=1e-12,rtol=1e-11)
    return result

def peak(x):
    """Peak of summed channel powers. Zero padding only samples the spectrum more finely."""
    check(x)
    y=x-x.mean(axis=0)
    if np.max(abs(y))<1e-12:return None
    nfft=max(len(x),16384)
    power=np.sum(abs(np.fft.rfft(y*np.hanning(len(x))[:,None],n=nfft,axis=0))**2,axis=1)
    hz=np.arange(len(power))*RATE/nfft
    idx=np.flatnonzero((hz>=.3)&(hz<=12))
    return float(hz[idx[np.argmax(power[idx])]])

def drift(real,sim,f):
    """Common complex projection versus time, no shifting or correction of traces."""
    check(real)
    check(sim)
    if real.shape!=sim.shape or not 0<f<RATE/2:raise ValueError("shape or frequency")
    width=RATE*(4 if f<1.5 else 2)
    w=np.hanning(width)
    phase=w*np.exp(-2j*np.pi*f*np.arange(width)/RATE)
    phase-=w*(phase.sum()/w.sum())
    starts=np.arange(0,len(real)-width+1,10)
    if len(starts)<4:return None
    ix=starts[:,None]+np.arange(width)
    a,b=(np.einsum('ijk,j->ik',z[ix],phase) for z in (real,sim))
    dot=np.sum(b*a.conj(),axis=1)
    scale=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    if min(scale)<1e-12 or min(abs(dot))<1e-12:return None
    theta=np.unwrap(np.angle(dot))/(2*np.pi)
    x=starts/RATE
    slope,bias=np.polyfit(x,theta,1)
    return dict(drift_hz=slope,span_s=x[-1]-x[0],first_cycles=theta[0],last_cycles=theta[-1],
                scatter_cycles=np.sqrt(np.mean((slope*x+bias-theta)**2)),
                coherence=np.mean(abs(dot)/scale),min_coherence=min(abs(dot)/scale),
                hops=len(x),window_s=width/RATE)

def partition(real,sim,band,frequency_difference):
    """Decompose the same-band phase cost. No resampling, shifting or optimizing."""
    n=len(real)
    freq=np.arange(n)*RATE/n
    pos=(freq>=band[0])&(freq<band[1])
    fft=np.fft.fft(np.stack([real,sim]),axis=1)
    fft[:,~pos]=0.
    a,b=np.fft.ifft(2*fft,axis=1)
    product=b*a.conj()
    joint=product.mean(axis=1)
    dc=joint.mean()
    harmonic=abs((joint*np.exp(-2j*np.pi*frequency_difference*np.arange(n)/RATE)).mean())
    per_t=abs(joint).mean()
    return dict(across_axes=abs(product).mean()-per_t,dispersed=per_t-harmonic,
                frequency=harmonic-abs(dc),offset=abs(dc)-dc.real)
