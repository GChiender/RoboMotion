"""Offline evidence interface. Never authorize on model-provided clearance."""
from .rgb_gate import signal,Evidence

def example(site,t):
    return dict(source='corridor_range',clock='observation',ms=t,robot='P30W',clear=True,site=site)

def verify(row,site,t):
    if type(row) is not dict or type(row.get('clear')) is not bool:return None
    if type(t) is not int or t<0 or type(row.get('ms')) is not int:return None
    if row!=dict(example(site,t),clear=row['clear']):return None
    return row['clear']

def local(row,site,t,strict=True):
    v=signal(Evidence(),verify(row,site,t),strict)
    if v['clearance_confirmed']:
        v.update(clearance_source=row['source'],clearance_clock=row['clock'],clearance_observed_ms=row['ms'])
    return v
