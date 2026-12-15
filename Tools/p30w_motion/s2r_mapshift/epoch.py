"""One-shot offline review. A successful review is not a driving permit."""
from s2r_obstruction.optic_gate import MAX_AGE_MS, MAX_GAP_MS, MIN_COUNT, MIN_SPAN_MS

MAP_AGE_MS=100
FINAL_AGE_MS=400

def _stamp(x):
    return type(x) is int and x>=0


class EpochGate:
    """One ordered source. Every closure and reopening increments its revision."""
    def __init__(self):
        self._now=self._captured=self._floor=self._version=-1
        self._clear()

    def _clear(self):
        self._word=None
        self._count=0
        self._first=-1

    def _event(self,decision,reason):
        return dict(decision=decision,reason=reason,count=self._count,
                    span_ms=self._captured-self._first if self._count else 0,
                    version=self._version)

    def _reject(self,reason):
        self._clear()
        return self._event('hold',reason)

    def frame(self,now_ms,captured_ms,version,reading,still=True):
        if not _stamp(now_ms) or now_ms<=self._now:
            return self._reject('clock')
        self._now=now_ms
        if not _stamp(captured_ms) or captured_ms>now_ms:
            return self._reject('time')
        if captured_ms<=max(self._captured,self._floor):
            return self._reject('repeat')
        gap=captured_ms-self._captured
        self._captured=captured_ms
        if not _stamp(version) or version<self._version:
            return self._reject('rollback')
        if version!=self._version:
            self._clear()
            self._version=version
        if now_ms-captured_ms>MAX_AGE_MS:
            return self._reject('image_stale')
        if still is not True:
            return self._reject('moving')
        if type(reading) is not str or reading not in ('open','closed'):
            return self._reject('unreadable')
        if self._word!=reading or gap>MAX_GAP_MS:
            self._clear()
            self._word=reading
            self._first=captured_ms
        self._count+=1
        return self._event('hold','observing')

    def reset(self,now_ms=None):
        """Discard evidence, preserving monotone watermarks across a soft reset."""
        if now_ms is not None:
            if not _stamp(now_ms) or now_ms<self._now:
                return self._reject('clock')
            self._now=now_ms
        self._floor=self._now
        return self._reject('reset')

    def decide(self,now_ms,map_ms,version,blocked,still=True):
        """Consume all accumulated evidence, even when the outcome is hold."""
        if not _stamp(now_ms) or now_ms<=self._now:
            return self._reject('clock')
        self._floor=self._now=now_ms
        if not _stamp(map_ms) or map_ms>now_ms:
            return self._reject('map_time')
        if not _stamp(version) or version<self._version:
            return self._reject('rollback')
        if version!=self._version:
            self._version=version
            return self._reject('revision')
        if now_ms-map_ms>MAP_AGE_MS or map_ms<self._captured:
            return self._reject('map_stale')
        if still is not True:
            return self._reject('moving')
        if self._count<MIN_COUNT or self._captured-self._first<MIN_SPAN_MS:
            return self._reject('incomplete')
        if now_ms-self._captured>FINAL_AGE_MS:
            return self._reject('expired')
        if type(blocked) is not bool or blocked!=(self._word=='closed'):
            return self._reject('conflict')
        out=self._event('replan' if blocked else 'go','matched')
        self._clear()
        return out
