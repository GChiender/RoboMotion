"""Absolute deadline timeline. Measurement rows stay in source order, independent of outcome."""
MS=1_000_000
STEP=20*MS
WARM_MS=3200

def partition(rows,cut_ms):
    """Quarantine any pair whose oldest bound may belong to the previous world."""
    if type(cut_ms) is not int or cut_ms<0 or cut_ms%20:raise ValueError('cut')
    cut=cut_ms*MS
    epoch=cut+WARM_MS*MS
    groups=dict(previous=[],mixed=[],warm=[],active=[])
    prev=None
    for i,row in enumerate(rows,7):
        serial,f,r,q,end,err=row
        if not all(type(v) is int for v in row) or serial!=i or err<0 or not f<r<=q<=end:raise ValueError('order')
        if prev and not (prev[2]<f and prev[4]+STEP<=end):raise ValueError('delivery')
        prev=row
        cat='previous' if r<=cut else 'mixed' if f-err<cut else 'warm' if r<=epoch-STEP else 'active'
        groups[cat].append(row)
    return groups

def local(rows,cut_ms):
    groups=partition(rows,cut_ms)
    offset=(cut_ms+WARM_MS)*MS
    nw=len(groups['warm'])
    if nw<6 or not groups['active']:raise ValueError('clock exhausted')
    def align(reg,first):
        ticks={}
        for j,(_,f,r,q,end,err) in enumerate(groups[reg],first):
            tick=((r-offset+STEP-1)//STEP)*20
            if tick in ticks or not ((tick-40)*MS<=f-offset<r-offset<=tick*MS<q-offset<end-offset):
                raise ValueError('capture tick')
            ticks[tick]=(j,f-offset,r-offset,q-offset,end-offset,err)
        return ticks
    return align('warm',7-nw),align('active',7)

def require_still(start,end):
    if not 0<=end-start<=230*MS:raise ValueError('invalid age at warm handoff')
