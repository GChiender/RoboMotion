"""Synthetic station observation audit. Reviews are requests only, never motion grants."""
from .optic import read_rgb

MAX_AGE_MS = 125
MAX_GAP_MS = 125
MIN_SPAN_MS = 200
MIN_COUNT = 3


class StationGate:
    """Call once at each expected sample or timeout, using monotone simulation milliseconds."""
    def __init__(self):
        self.now = self.seen = -1
        self._reset('initial')

    def _reset(self,reason):
        self.kind,self.first,self.count = 'unknown',-1,0
        return dict(decision='hold',reason=reason,count=0,span_ms=0)

    def sample(self,now_ms,still,captured_ms=None,image=None):
        if type(now_ms)!=int or now_ms<0 or now_ms<=self.now:
            return self._reset('clock')
        self.now = now_ms
        if type(captured_ms)!=int or captured_ms<0 or captured_ms>now_ms:
            return self._reset('absent_or_future')
        gap = captured_ms-self.seen
        if gap<=0:
            return self._reset('repeat_or_reorder')
        self.seen = captured_ms
        if still is not True:
            return self._reset('moving')
        if now_ms-captured_ms>MAX_AGE_MS:
            return self._reset('stale')
        kind = read_rgb(image)['reading']
        if kind=='unknown':
            return self._reset('uncertain')
        if kind!=self.kind or gap>MAX_GAP_MS:
            self.kind,self.first,self.count = kind,captured_ms,0
        self.count += 1
        span = captured_ms-self.first
        ready = self.count>=MIN_COUNT and span>=MIN_SPAN_MS
        return dict(decision='review_'+kind if ready else 'hold',reason='stable' if ready else 'confirming',
                    count=self.count,span_ms=span)
