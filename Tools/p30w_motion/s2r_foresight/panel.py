"""Station review only. No command or dispatch operations."""
from s2r_earlystop.inspection import Reader
from s2r_initial.panel import MAX_MS

from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from PIL import Image

@dataclass(frozen=True,eq=False)
class Ticket:
    site:str
    station:int
    action:str
    issued_ms:int

@dataclass(frozen=True)
class Contact:
    ticket:Ticket
    source:str
    sequence:int
    sample_ms:int
    receive_ms:int
    running:bool
    tripped:bool

def invalid(t,ms,rows):
    """Two samples from a trusted in-process input. This does not authenticate a network."""
    if type(rows) is not tuple or len(rows)!=2:
        return 'sample_count'
    for r in rows:
        if type(r) is not Contact or r.ticket is not t:
            return 'wrong_ticket'
        if type(r.source) is not str or r.source!=f'{t.site}/{t.station}/contact':
            return 'wrong_source'
        if not all(type(x) is int and x>=0 for x in (r.sample_ms,r.receive_ms,r.sequence)):
            return 'format'
        if not t.issued_ms<r.sample_ms<=r.receive_ms<=ms:
            return 'order'
        if r.running is not True or r.tripped is not False:
            return 'trip' if r.tripped is True and r.running is False else 'conflict'
    x,y=rows
    if x.sequence+1!=y.sequence or x.receive_ms>=y.receive_ms:
        return 'counter'
    if not 200<=y.sample_ms-x.sample_ms<=400:
        return 'spacing'
    if ms-y.sample_ms>200:
        return 'stale'
    return None


def pixels(frame):
    if not isinstance(frame,Image.Image) or frame.mode!='RGB' or frame.size!=(192,116):
        raise ValueError('image format')
    return sha256(frame.tobytes()).digest()


class Review:
    """One new object per offline job. A picture alone can only begin a check.

    read(ticket) arms a trusted simulation contact buffer at observation time.
    Its returned callable polls the buffer at consume time, without waiting.
    There is no network reader or real actuator here. A result may only veto
    the existing policy. The caller must preserve all original interlocks.
    """
    def __init__(self,site,read=None):
        if type(site) is not str or not site.strip():raise ValueError('site')
        self.site=site
        self._read=read
        self.camera=Reader(True)
        self.reason=None
        self._open=None
        self._done=set()
        self._last=-1
        self._lock=RLock()
        self._polling=False

    def _deny(self,why):
        if self.reason is None:self.reason=why
        self._open=None
        return False

    def observe(self,ms,station,action,frame):
        """True only means pending. No receipt is issued here."""
        with self._lock:
            if self.reason:return False
            if (self._polling or self._open is not None or type(ms) is not int or ms<=self._last
                or type(station) is not int or station!=len(self._done)+1 or station>3
                or type(action) is not str or not action.strip() or action in self._done):
                return self._deny('unexpected_observation')
            try:
                sig=pixels(frame)
                vote=self.camera.vote(frame)
            except Exception:return self._deny('image')
            if vote!='normal':return self._deny('image_'+vote)
            t=Ticket(self.site,station,action,ms)
            self._open=(t,sig,None)
            try:poll=None if self._read is None else self._read(t)
            except Exception:return self._deny('source_error')
            if self.reason:return False
            self._open=(t,sig,poll)
            return True

    def consume(self,ms,station,action,frame,approved):
        """Return one station receipt only after checking the original approval."""
        with self._lock:
            if self.reason:return False
            if self._open is None:return self._deny('not_pending')
            t,sig,poll=self._open
            self._open=None
            if approved is not True:return self._deny('upstream')
            if (type(ms) is not int or not 0<=ms-t.issued_ms<=MAX_MS or
                type(station) is not int or type(action) is not str or
                (station,action)!=(t.station,t.action)):
                return self._deny('binding')
            if poll is None:return self._deny('missing')
            try:
                if pixels(frame)!=sig:return self._deny('changed_frame')
                self._polling=True
                try:why=invalid(t,ms,poll(ms))
                finally:self._polling=False
                if pixels(frame)!=sig:return self._deny("changed_frame")
            except Exception:return self._deny('source_error')
            if self.reason or self._open is not None:return self._deny('overlap')
            if why:return self._deny(why)
            self._last=ms
            self._done.add(action)
            return True

    def finish(self,original_passed):
        with self._lock:
            if not self.reason and original_passed is True and self._open is None and len(self._done)==3:
                return 'EVIDENCE_MATCH'
            self._deny('incomplete' if original_passed is True else 'upstream')
            return 'REVIEW'
