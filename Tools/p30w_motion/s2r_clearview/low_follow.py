"""After verified side approach, temporarily inspect low foreground across the center."""
from .low import Layers,NAMES

METHODS=(*NAMES,'follow20')
REACQUIRE_MS=1300

class Follow(Layers):
    def __init__(self,reference,deg,grade=(0.,0.)):
        super().__init__(reference,deg,grade)
        self.previous=None
        self.until=None

    def sample(self,t_ms,depth):
        votes=super().sample(t_ms,depth)
        if self.previous is None or t_ms-self.previous!=50:
            self.until=None
        self.previous=t_ms
        side=votes['high95_side20']
        full=votes['all20']
        trigger=side['quality']=='ok' and side['side'] and not side['high']
        armed=bool(trigger or (self.until is not None and t_ms<=self.until))
        # The timer enables inspection, never an alarm or a clearance decision.
        unknown=side['quality']!='ok' or (armed and full['quality']!='ok')
        warning=int(not unknown and (side['warning'] or (armed and full['warning'])))
        if armed and not unknown and full['warning']:
            self.until=t_ms+REACQUIRE_MS
        votes['follow20']=dict(quality='uncertain' if unknown else 'ok',warning=warning,armed=int(armed))
        return votes
