"""Read canonical policy records and test for a pure association-label change."""
from collections import Counter
from hashlib import sha256
from .history import canonical

ID_PATHS={'decision.people[].track_id','decision.occupancy[].evidence.lane10.track_id'}

def digest(x):
    return sha256(canonical(x).encode()).hexdigest()

def differences(a,b,key):
    if type(a)!=type(b):
        yield key
    elif isinstance(a,list):
        if len(a)!=len(b):yield key+'.length'
        for v,w in zip(a,b):yield from differences(v,w,key+'[]')
    elif isinstance(a,dict):
        for name in sorted(a.keys()|b.keys()):
            if name not in a or name not in b:
                yield key+'.'+name
            else:yield from differences(a[name],b[name],key+'.'+name)
    elif a!=b or (isinstance(a,float) and repr(a)!=repr(b)):
        yield key

def renamed(a,key,convert):
    if key in ID_PATHS and type(a) is int:return convert.get(a,a)
    if isinstance(a,list):return [renamed(v,key+'[]',convert) for v in a]
    if isinstance(a,dict):return {k:renamed(v,key+'.'+k,convert) for k,v in a.items()}
    return a

def compare(a,b,renumber):
    if (any(type(i) is not int or i<=0 for pair in renumber.items() for i in pair)
        or len(set(renumber.values()))!=len(renumber)):
        raise ValueError('track labels must be positive and unique')
    fields=Counter()
    for k,v,w in zip(('ego','decision'),a,b,strict=True):
        fields.update(differences(v,w,k))
    orig=digest(a);target=digest(b)
    if bool(fields)!=(orig!=target):raise ValueError('field list does not explain exact digest')
    remapped=[a[0],renamed(a[1],'decision',renumber)]
    return dict(identical=orig==target,remapped=digest(remapped)==target,fields=fields)
