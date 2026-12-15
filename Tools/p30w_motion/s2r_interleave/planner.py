"""Select registered independent rooms before seeing the outcome of this batch."""
from functools import lru_cache
from .clock import PREVIOUS,trace,read
from s2r_pairpath.schedule import plan
def select_clock(samples):
    feasible=[]
    for arm,slack in samples.items():
        if arm not in ('overlap10','overlap15') or not slack or any(type(x)!=int for x in slack):
            raise ValueError('unsupported timing')
        if min(slack)>=0:feasible.append((-min(slack),arm))
    return min(feasible)[1] if feasible else None

def choose(pool,minutes,mandatory):
    costs={s:c for s,_,_,c in pool}
    if (len(costs)!=len(pool) or not set(mandatory)<=costs.keys() or len(mandatory)!=len(set(mandatory))
        or type(minutes)!=int or minutes<=0 or any(type(x)!=int or x<=0 for x in costs.values())):
        raise ValueError('bad budget or sites')
    chosen=solve(tuple(sorted(pool)),tuple(sorted(mandatory)))
    best=next((ids for cost,ids in chosen if cost<=minutes),())
    return list(mandatory)+[s for s in best if s not in mandatory] if best else []

@lru_cache(32)
def solve(pool,must):
    # Equal masks and count have identical value for every future selection.
    states={(0,0,0):(0,())}
    families={}
    for site,family,mode,c in pool:
        f=1<<families.setdefault(family,len(families))
        m={'hybrid':1,'gpt':2}[mode]
        new=states.copy() if site not in must else {}
        for (mask,n,methods),(duration,order) in states.items():
            key=(mask|f,n+1,methods|m)
            item=(duration+c,order+(site,))
            if key not in new or item<new[key]:new[key]=item
        states=new
    return [(cost,ids) for _,_,_,cost,ids in sorted(
        (-mask.bit_count(),-n,-methods.bit_count(),cost,ids)
        for (mask,n,methods),(cost,ids) in states.items())]

@lru_cache(None)
def candidates():
    data,allowed=plan()
    estimates={r['site']:(int(r['end_ms'])*11+599999)//600000 for r in read(PREVIOUS/'候选/执行.csv')}
    return [(r['site'],r['family'],r['mode'],estimates[r['site']]) for r in data if r['site'] in allowed]

def propose(minutes,must=()):
    pool=candidates()
    arm=select_clock({a:[x['slack_ns'] for x in trace(a)[:576]] for a in ['overlap10','overlap15']})
    sites=choose(pool,minutes,must)
    chosen=[r for r in pool if r[0] in sites]
    return dict(state=('NO_CLOCK' if not arm else 'PROPOSED' if sites else 'NO_BUDGET'),
        profile=arm,minutes=minutes,required=list(must),estimated_minutes=sum(x[3] for x in chosen),
        families=len({x[1] for x in chosen}),modes=sorted({x[2] for x in chosen}),
        order=sites if arm else [],deferred=[x[0] for x in pool if x[0] not in sites or not arm],
        device=False,authorized=False,transit=False,simulation=True)
