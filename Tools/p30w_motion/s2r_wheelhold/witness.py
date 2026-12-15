"""Additional in-process evidence can only veto a simulated approval."""
from dataclasses import dataclass
from threading import RLock
from unittest.mock import patch

from s2r_foresight.panel import Review,Ticket,pixels
from s2r_station import gate
from s2r_station.gate import connect as pair

@dataclass(frozen=True)
class Count:
    ticket:Ticket
    source:str
    seq:int
    at:int
    rx:int
    value:int

def inspect(t,now,frames):
    """Return reason and a finite, serializable observation trail."""
    ledger=[]
    if type(frames) is not tuple or len(frames)!=3:return 'count',ledger
    for r in frames:
        if type(r) is not Count or r.ticket is not t:return 'binding',ledger
        if type(r.source) is not str or r.source!=f'{t.site}/{t.station}/shaft':return 'source',ledger
        if any(type(n) is not int or not 0<=n<2**63 for n in (r.seq,r.at,r.rx,r.value)):return 'format',ledger
        ledger.append(dict(seq=r.seq,at=r.at,rx=r.rx,pulses=r.value,source=r.source))
        if not t.issued_ms<r.at<=r.rx<=now or r.rx-r.at>50:return 'time',ledger
    if now-frames[-1].at>200:return 'stale',ledger
    for a,b in zip(frames,frames[1:]):
        if b.seq!=a.seq+1 or b.at-a.at!=200 or b.rx<=a.rx:return 'order',ledger
        if b.value==a.value:return 'frozen',ledger
        if not 160<=b.value-a.value<=240:return 'rate',ledger
    return None,ledger


def connect(site,contact,witness):
    """One simulation per process. Bind at capture, poll once before the original Guard signs."""
    observations=[]
    class Triple(Review):
        def observe(self,*args):
            with self._lock:
                if not super().observe(*args):return False
                self.binding,sig,_=self._open
                self.signature=sig
                self.poll=None
                if witness is not None:
                    try:self.poll=witness(self.binding)
                    except Exception:pass
                return self.reason is None

        def consume(self,ms,station,action,frame,approved):
            with self._lock:
                if not super().consume(ms,station,action,frame,approved):return False
                t=self.binding
                samples=[]
                if witness is None:reason='missing'
                elif not callable(self.poll):reason='unavailable'
                else:
                    try:
                        self._polling=True
                        reason,samples=inspect(t,ms,self.poll(ms))
                        if pixels(frame)!=self.signature:reason='frame_changed'
                    except Exception:reason='unavailable'
                    finally:self._polling=False
                if self.reason or self._open is not None:reason='overlap'
                observations.append(dict(station=station,action=action,capture=t.issued_ms,decision=ms,
                                         samples=samples,reason=reason or 'matched'))
                if reason is not None:return self._deny('shaft_'+reason)
                return True

    with patch.object(gate,'Review',Triple):
        return (*pair(site,contact),observations)
