"""In-memory probes of the existing dispatch adapter. No motion output."""
from contextlib import closing
from typing import NamedTuple
from patrol30.dispatch import Dispatch

class Evidence(NamedTuple):
    alarm:bool=False
    person:bool=False
    unknown:bool=False
    valid:bool=True

def probe(obs,running=False):
    with closing(Dispatch('archive',':memory:')) as d:
        if d.tick(0,True,clearance_confirmed=True)['status']!='QUEUED':
            raise ValueError('warm graph')
        if running and not d.tick(200,True,clearance_confirmed=True)['permit']:
            raise ValueError('warm graph')
        return d.tick(220 if running else 200,not running,**obs)

def signal(evidence,proof,strict=True):
    if proof is not None and type(proof) is not bool:raise ValueError('invalid proof')
    if not isinstance(evidence,Evidence) or not all(type(v) is bool for v in evidence):raise ValueError('invalid visual')
    # Unknown clearance is unobservable. A negative proof is a direct occupancy veto.
    unseen=evidence.unknown or (strict and proof is None)
    busy=evidence.alarm or (strict and proof is False)
    return dict(person=evidence.person,occupied=busy,visible=not unseen,
        healthy=evidence.valid,clearance_confirmed=proof is True)

def snapshot(record,now):
    """Isolated 20 ms evidence check. This is not the continuous, latching gate."""
    views=record['views']
    if now<record['ready_ns']:return Evidence(unknown=True,valid=False)
    age=record['age_ns']+record['conversion_ns']+now-record['ready_ns']
    complete=[v['camera'] for v in views]==['video0','video2']
    valid=complete and record['strict_links'] and not record['invalid'] and 0<=age<=230_000_000
    return Evidence(any(v['alarm'] for v in views),any(v['near'] or v['uncertain'] for v in views),
                    not complete,valid)
