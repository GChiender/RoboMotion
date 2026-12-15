"""Observer-only test on fixed recorded estimates. Never grant or infer an actual movement."""
from s2r_newaisle.texture_run import require
from s2r_crossdepth.common_score import load
from .fault import PairGate


def replay(monitor,original,start,release):
    """Return the first veto observable by the existing release time on this fixed trajectory."""
    front={};rear={};wide=[]
    prev={}
    for name,t,raw in original:
        if t<start:prev[name]=raw
        h=prev[name]
        if name=='depth':wide.append((t,h))
        else:(front if name=='front' else rear)[6+t//100]=h
    g=PairGate(rear)
    j=0
    for t,serial,x,y in monitor:
        if t>release:break
        i=j
        while j<len(wide) and wide[j][0]+80<=t:j+=1
        if g.tick(t,serial,front.get(serial),wide[i:j],(x,y)):
            return t
    return None


def boundary(site,root,release,expected):
    path=root/'early'/site/'original/单穿/stream.json'
    source=load(path)
    series=[(v[0],v[1],v[-2],v[-1]) for v in source['monitor'] if v[0]<=release]
    original=[(c,t,x) for c,t,x,*_ in source['captured'] if t<=release]
    require(replay(series,original,6800,release)==expected,'same phase replay')
    offsets=range(0,1001,20)
    def sweep(label,values):
        blocked=[];miss=[]
        for dt in offsets:
            t=replay(series,values,release-dt,release)
            if t is None:miss.append(dt)
            else:blocked.append(dt)
        return dict(site=site,check=label,release_ms=release,step_ms=20,positions=len(offsets),
                    by_release=len(blocked),too_late=len(miss),min_detected_ms=min(blocked,default=None),
                    max_missed_ms=max(miss,default=None),all_from_ms=max(miss,default=-20)+20 if blocked else None)
    return sweep('frozen_digest',original)


def constant_control():
    """A real still stream of identical bytes is indistinguishable to a digest-only veto."""
    g=PairGate({i:'rear' for i in range(50)})
    for i in range(180):
        if g.tick(20*i,i//5,'front',[(20*i,'wide')] if i%2==0 else [],(0.,0.)):
            return i*20
    return None
