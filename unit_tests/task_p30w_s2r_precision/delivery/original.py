"""Pure offline diagnostics. No motion output or live receiver."""
from s2r_async.lease import MS,STEP,TTL
from s2r_async.clock_wire import CAP
from bisect import bisect_right,bisect_left

def combine(primary,secondary):
    return primary,0,0

def link(rows,t,rx,cap):
    return None

def margin(old_stamp,err,ready):
    return old_stamp+TTL-ready
