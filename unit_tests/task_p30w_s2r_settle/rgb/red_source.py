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
    return dict(person=evidence.person,occupied=evidence.alarm,visible=not evidence.unknown,
        healthy=evidence.valid,clearance_confirmed=proof is True)
