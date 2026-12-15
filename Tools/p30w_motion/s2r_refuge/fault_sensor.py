"""Simulated packet delivery and sample generation only. No actuator entry point."""
from contextlib import contextmanager
from unittest.mock import patch
from s2r_async import route
from s2r_recovery.delivery import Range

ONSET=11200


@contextmanager
def injection(mode):
    """Suppress only new samples. Keep scheduled arrivals, exposure cadence and expiry."""
    dropped=[]
    if mode=='range':
        original=Range.read

        def read(self,t,current,on=True):
            if t>=ONSET and t%40==0 and on:
                dropped.append(t)
            return original(self,t,current,on and t<ONSET)

        with patch.object(Range,'read',read):
            yield dropped
    elif mode=='rgb':
        original=route.Camera.capture

        def capture(self,t,flags):
            if t<ONSET:
                return original(self,t,flags)
            # Advance exposure and service clock as usual. Suppress this pair only.
            with patch.object(self.c,'add',return_value=None) as add:
                original(self,t,flags)
            if add.call_count!=1 or self.records[-1][-1]!=1:
                raise ValueError('unexpected camera output')
            dropped.append(t)
            self.records[-1]=(*self.records[-1][:-1],0)
            for i in (-2,-1):
                self.exposures[i]=(*self.exposures[i][:-1],0)

        with patch.object(route.Camera,'capture',capture):
            yield dropped
    else:
        raise ValueError('unsupported fault')
