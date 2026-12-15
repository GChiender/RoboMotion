import numpy as np

def fold(f,fs):
    if not (0<=f<np.inf and 0<fs<np.inf):raise ValueError("frequency")
    return abs((f+fs/2)%fs-fs/2)

def valid(t,x):
    if (t.ndim!=1 or t.dtype.kind!='i' or len(t)<2 or x.shape!=(len(t),3)
        or not np.isfinite(x).all() or not ((np.diff(t)>0)&(np.diff(t)<=6000000)).all()):
        raise ValueError('raw angular velocity clock')


def mean_rate(t,x,a,b):
    """Integrate a piecewise-linear vector exactly. Timestamps are integer ns."""
    valid(t,x)
    if (a.ndim!=1 or b.shape!=a.shape or a.dtype.kind!='i' or b.dtype.kind!='i' or
        not ((a<b)&(a>=t[0])&(b<=t[-1])).all()):raise ValueError('bounds')
    dt=np.diff(t)[:,None]
    sums=np.vstack((np.zeros((1,3)),np.cumsum(.5*dt*(x[:-1]+x[1:]),axis=0)))
    def integral(q):
        i=np.maximum(0,t.searchsorted(q)-1)
        u=(q-t[i])[:,None]
        return sums[i]+u*(x[i]+.5*(x[i+1]-x[i])*u/dt[i])
    return (integral(b)-integral(a))/(b-a)[:,None]


def omit(t,x,lo,hi):
    """Diagnostic, acausal. Subtract a reflected FFT band on a near-5ms uniform grid."""
    valid(t,x)
    if not 0<lo<hi<95:raise ValueError('band')
    s=(t-t[0])*1.e-9
    grid=np.linspace(0.,s[-1],int(round(s[-1]*200))+1)
    if len(grid)<201:raise ValueError('length')
    uniform=np.column_stack([np.interp(grid,s,c) for c in x.T])
    mirrored=np.concatenate((uniform,uniform[-2:0:-1]))
    z=np.fft.rfft(mirrored,axis=0)
    f=np.fft.rfftfreq(len(mirrored),grid[1])
    z[(f<lo)|(f>=hi)]=0.
    band=np.fft.irfft(z,n=len(mirrored),axis=0)[:len(grid)]
    return x-np.column_stack([np.interp(s,grid,c) for c in band.T])


def peak(s,x,upper):
    if (s.ndim!=1 or x.ndim!=2 or x.shape[0]!=len(s) or not np.isfinite(x).all()
        or not np.isfinite(s).all() or not (np.diff(s)>0).all() or upper<=1):raise ValueError('spectrum')
    if len(s)<20:return None
    sec=s-s[0]
    weights=.5-.5*np.cos(sec*(2*np.pi/sec[-1]))
    centered=(x-np.average(x,axis=0,weights=weights))*weights[:,None]
    if np.max(abs(centered))<1e-9:return None
    grid=np.arange(100,int(round(upper*100))+1)*.01
    power=[]
    for freq in np.array_split(grid,(len(grid)+99)//100):
        coef=np.exp((2j*np.pi)*np.outer(freq,sec))@centered
        power.extend(np.sum(abs(coef)**2,axis=1))
    return float(grid[np.argmax(power)])


def metrics(y,r):
    if y.shape!=r.shape or y.ndim!=2 or not np.isfinite([y,r]).all():raise ValueError('values')
    a=y-y.mean(0)
    b=r-r.mean(0)
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(rmse=float(np.sqrt(np.mean((y-r)**2))),centered_rmse=float(np.sqrt(np.mean((a-b)**2))),
                alignment=float(np.sum(a*b)/norm) if norm>1.e-12 else None,
                optical_std=float(np.sqrt(np.mean(a*a))),reference_std=float(np.sqrt(np.mean(b*b))))

def design(a,b,freq):
    """Each row observes a frame-to-frame box average of continuous angular velocity."""
    if (a.shape!=b.shape or a.ndim!=1 or not np.isfinite([a,b]).all() or
        not np.all(b>a) or not all(0<f<np.inf for f in freq)):raise ValueError('interval')
    mid=(a+b)*.5
    columns=[np.ones(len(a)),mid]
    for f in freq:
        gain=np.sinc(f*(b-a))
        columns.extend([gain*np.cos(2*np.pi*f*mid),gain*np.sin(2*np.pi*f*mid)])
    return np.column_stack(columns)


def transfer(a,b,x,c,d,freq):
    A=design(a,b,freq)
    if len(a)<A.shape[1] or np.linalg.cond(A)>1e5:raise ValueError('unidentifiable')
    return design(c,d,freq)@np.linalg.lstsq(A,x,rcond=None)[0]
