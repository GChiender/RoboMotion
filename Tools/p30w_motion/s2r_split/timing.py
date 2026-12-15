"""Evidence audit for per-frame GPU handoff and potential displacement of misses."""
from .guard import require

def gate(prev,row,enabled):
    expected=enabled and prev is not None and int(prev['age_ns'])>=150_000_000
    a,b,c=(int(row[k+'_ns']) for k in ['decoded','resume','primary'])
    require(int(row['gated'])==int(expected) and a<=b<=c and (not expected or int(prev['feature_ns'])<=b),'GPU boundary')
    return b-a

def chain(tape):
    out=[];last=-4
    for i,row in enumerate(tape):
        if int(row['age_ns'])>=150000000:last=i
        out.append(i-last if i-last<=2 else -1)
    return out
