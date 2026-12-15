"""All sensor stamps are integer nanoseconds. Wall time only paces the viewer."""


def previous(stamps,t):
    i=int(stamps.searchsorted(t,side='right'))-1
    return i if i>=0 else None


def phase(spans,t):
    if t<spans[0][1]:
        return 'init'
    return next((name for name,start,end in spans if start<=t<end),'end')


def advance(t,elapsed,rate,paused):
    return t if paused else t+min(max(0.,elapsed),.1)*rate
