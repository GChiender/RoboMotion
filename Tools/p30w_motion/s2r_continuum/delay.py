"""A single artificial hand-off delay, independent of the GPU timing experiment."""
RX=183877304970
BOUND=184000000000
def profile(mode,arrivals,durations):
    if (mode not in ('edge','over','fresh') or not arrivals or len(arrivals)!=len(durations) or
        any(type(n)!=int or n<=0 for n in (*arrivals,*durations)) or
        any(a>=b for a,b in zip(arrivals,arrivals[1:]))):
        raise ValueError('invalid arrival or charge')
    out=list(durations)
    if mode!='fresh':
        n=arrivals.index(RX)
        if RX+out[n]>BOUND:raise ValueError('cannot hasten a delivery')
        out[n]=BOUND-RX+int(mode=='over')
    return out
