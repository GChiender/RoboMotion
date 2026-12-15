"""Counterfactual six-frame windows. Time slots are real, faults are artificial."""
from .tiles import windows,detect

def region(first,live,kind):
    if kind not in ('partial','bottom','center'):
        raise ValueError('unknown challenge')
    h,w=live.shape[:2]
    section={'partial':(slice(0,3*h//4),slice(None)),
             'bottom':(slice(3*h//4,h),slice(None)),
             'center':(slice(3*h//8,5*h//8),slice(3*w//8,5*w//8))}[kind]
    result=live.copy()
    result[section]=first[section]
    return result

def event(t,scores,threshold):
    if not set(scores)<=set(windows(t)):
        raise ValueError('no complete evidence')
    for i in sorted(scores):
        code=detect(scores[i],threshold)
        if code:
            host=t[i][2]-t[0][2]
            return dict(found=1,frame=i+1,reason=code,raw_ms=(t[i][1]-t[0][1])/1e6,
                        host_ms=host/1e6,after_second_ms=(t[i][2]-t[1][2])/1e6,
                        by250=int(host<=250_000_000))
    return dict(found=0,frame=None,reason=0,raw_ms=None,host_ms=None,after_second_ms=None,by250=0)
