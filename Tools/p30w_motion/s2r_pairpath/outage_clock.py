"""Rebase captured C2 in integer ns. No generated timestamps on lost frames."""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
from s2r_camloop.boot_source import cameras
from s2r_camloop.timing import MS,tick,timeline,clock_gate
from s2r_camloop.boot import require
from s2r_async.schedule import Calendar

START={'burst':326,'both':326,'front':130,'rear':227}

@lru_cache(None)
def raw():
    c=cameras('C')
    f,r=[c[name,2] for name in ('video2','video0')]
    require(f['boot']==r['boot'] and f['hz']==r['hz']==10,'C2 identity')
    return tuple({int(row[0]):tuple(map(int,row[1:3])) for row in stream['frames']} for stream in (f,r))

@lru_cache(None)
def table(tag):
    left,right=raw()
    first=START[tag]
    zero=max(left[first][0],right[first][0])
    margins=[r[-1] for r in timeline('edge10').values()]
    records=[]
    ordinal=7
    prior=-100
    for seq in range(first,first+(190 if tag in ('burst','both') else 150)):
        def get(cam):
            if seq not in cam:return None,None
            return tuple(t-zero for t in cam[seq])
        f,da=get(left)
        r,db=get(right)
        lost='both' if f is None and r is None else 'front' if f is None else 'rear' if r is None else ''
        mask=tag=='rear' and seq==306
        if mask:lost='rear'
        row=dict(case=tag,seq=seq,serial=seq-first+6,zero=zero,f=f,r=r,da=da,db=db,missing=lost,
                 mask=int(mask),service_seq=None,ordinal=None,render=None,stamp=None,due=None,end=None,margin=None)
        if not lost:
            donor=seq-15 if tag=='both' and 405<=seq<=412 else seq
            lag_f=left[donor][1]-left[donor][0]
            lag_r=right[donor][1]-right[donor][0]
            due=max(f+lag_f,r+lag_r)
            when=tick(max(f,r))
            require(when>prior and when*MS-40*MS<=min(f,r)<=max(f,r)<=when*MS<due,'causal render')
            row.update(service_seq=donor,ordinal=ordinal,render=when,stamp=min(f,r),due=due,
                       end=due+10*MS,margin=margins[seq-first])
            prior=when
            ordinal+=1
        records.append(row)
    return tuple(records)

def as_schedule(tag):
    return {v['render']:(v['ordinal'],v['f'],v['r'],v['due'],v['end'],v['margin'])
            for v in table(tag) if not v['missing']}

@contextmanager
def instrument(tag):
    """The renderer uses dense storage indices. Restore actual sequence gaps at enqueue."""
    from s2r_camloop import run
    timeline_view=as_schedule(tag)
    lookup={v['ordinal']-1:v for v in table(tag) if not v['missing']}
    wire={v['render']:(v['serial']+1,v['stamp'],max(v['f'],v['r']),v['due'],v['end'],v['margin'])
          for v in lookup.values()}
    submit=Calendar.add
    def enqueue(self,row,early=()):
        i=row[0]
        if i<6:return submit(self,row,early)
        item=lookup[i]
        require((row[1],row[2],row[3])==(item['f'],item['end'],item['margin']) and not early,'capture mapping')
        return submit(self,(item['serial'],item['stamp'],*row[2:]),early)
    def clock(profile):
        require(profile==tag,'profile mismatch')
        return timeline_view
    def gate(schedule):
        require(schedule==timeline_view,'unexpected clock')
        return clock_gate(wire)
    with patch.object(run,'timeline',clock),patch.object(run,'clock_gate',gate),patch.object(Calendar,'add',enqueue):
        yield
