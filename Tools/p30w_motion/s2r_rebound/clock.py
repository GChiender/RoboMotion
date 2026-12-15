"""Offline, single-writer simulation. No hardware, network, path planning or motion authority.

One object per non-reusable (job, first exposure) key. Each call occurs on
the same serialized map scheduler. In particular commit and follow consume
its own snapshot in the very event that records an effect. Do not send an
earlier reply to a remote actuator. Availability and identity are inputs
from the scheduler, not established by this simulator.
"""
from s2r_mapshift.epoch import EpochGate
from s2r_mapshift.epoch_current import decide_current


def _uint(t):
    return type(t) is int and t>=0


def _hold(reason):
    return dict(decision='hold',reason=reason)


class Slot:
    """Trusted precheck, local compare and apply, then optional archived handoff audit."""

    def __init__(self,key,start):
        if type(key) is not str or not key.strip() or not _uint(start):
            raise ValueError('review identity')
        self.key=key
        self.start=start
        self._client=EpochGate()
        self._owner=EpochGate()
        self._dead=None
        self._count=0
        self._sent=False
        self._consumed=False
        self._handoff=None

    def _reject(self,why):
        self._dead=self._dead or why
        self._handoff=None
        return _hold(self._dead)

    def cancel(self):
        """Local cancellation, serialized before commit or before the next handoff."""
        return self._reject('revoked')

    def frame(self,now,captured,revision,reading,still=True):
        if self._dead or self._sent or self._consumed:
            return self._reject('phase')
        if (not _uint(captured) or self._count>=3 or captured!=self.start+100*self._count):
            return self._reject('order')
        self._count+=1
        self._client.frame(now,captured,revision,reading,still)
        r=self._owner.frame(now,captured,revision,reading,still)
        if r['count']!=self._count:
            return self._reject(r['reason'])
        return _hold('observing')

    def prepare(self,now,stamp,rev,blocked,still=True):
        if (self._dead or self._sent or self._consumed or self._count!=3 or
                not _uint(now) or now!=self.start+400):
            return self._reject('prepare')
        result=self._client.decide(now,stamp,rev,blocked,still)
        if result['decision']=='hold':
            return self._reject(result['reason'])
        self._request=result['decision']
        self._sent=True
        return _hold('proposed')

    def commit(self,key,arrived,now,stamp,rev,blocked,*,still=True,online=True,localized=True):
        """Accept the proposal exactly once and only at the scheduled instant."""
        if self._consumed or self._dead:
            return self._reject('consumed')
        self._consumed=True
        if (type(key) is not tuple or len(key)!=2 or type(key[0]) is not str or
                not _uint(key[1]) or key!=(self.key,self.start) or not self._sent):
            return self._reject('identity')
        if not _uint(now) or now!=self.start+600:
            return self._reject('deadline')
        if not _uint(arrived) or not self.start+400<=arrived<=now:
            return self._reject('missing_request')
        if online is not True or localized is not True:
            return self._reject('unavailable')
        result=decide_current(self._owner,now,stamp,rev,blocked,still)
        if result['decision']=='hold':
            return self._reject(result['reason'])
        if result['decision']!=self._request:
            return self._reject('disagree')
        self._handoff=(now,rev,blocked,0,None)
        return result

    def follow(self,now,stamp,rev,blocked,event,*,online=True,localized=True):
        """Audit a subsequent archived status, never synthesize ACCEPTED."""
        if self._handoff is None:
            self._reject('no_review')
            return False
        due,epoch,closed,i,plan=self._handoff
        self._handoff=None
        if (not _uint(now) or not _uint(stamp) or now!=stamp or now!=due or
                not _uint(rev) or rev!=epoch or blocked is not closed or
                online is not True or localized is not True or type(event) is not dict):
            return False
        route=(event.get('job'),event.get('cursor'))
        if (type(route[0]) is not str or not route[0].strip() or not _uint(route[1]) or
                not _uint(event.get('ms')) or event['ms']!=now or
                event.get('stopped') is not True or (plan is not None and plan!=route)):
            return False
        # An immediately accepted leg can use only the original, still-open route.
        if i==0 and route[0]==self.key:
            return (event.get('status')=='ACCEPTED' and event.get('block') is False
                    and event.get('ok') is False and not closed)
        # A new route must have its own ordered scheduler clearance and final check.
        expected='ACCEPTED' if i==12 else 'QUEUED' if i==11 else 'HOLD'
        if (event.get('status')!=expected or event.get('block') is not (i==0)
                or event.get('ok') is not (1<=i<=11)):
            return False
        if i==12:
            return True
        self._handoff=(now+200,epoch,closed,i+1,route)
        return False
