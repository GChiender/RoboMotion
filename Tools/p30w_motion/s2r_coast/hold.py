"""Compare the two archived keepers, without modifying either implementation."""
from s2r_frontier.age import delayed
from s2r_arrival import pulse

def candidate(ms,sync):
    if type(ms)!=int or ms!=100 or sync is not True:raise ValueError("unregistered clock")
    return pulse.controller()
