"""Synthetic arrival timetable and ordered handoff for a shared single-GPU detector."""
from threading import Condition
from pathlib import Path
import json,sys

ARMS=('serial15','overlap15','overlap10','serial10','serial0','overlap0')


def clock(events,hz):
    if hz not in (0,10,15) or not events or not all(type(v)==int for v in events):
        raise ValueError('invalid clock')
    if any(a>=b for a,b in zip(events,events[1:])):
        raise ValueError('invalid order')
    return [i*10**9//(hz or 10) for i in range(-8,0)]+[v-events[0] if hz else 0 for v in events]


def timeline():
    from s2r_rate.clock import observations
    return {str(hz):clock([int(v[5]) for v in observations(step,None)[:576]],hz)
            for hz,step in [(15,2),(10,3),(0,3)]}


class Order:
    def __init__(self):
        self.condition=Condition()
        self.next=0
        self.entered=False

    def enter(self,idx,timeout=10):
        with self.condition:
            if not self.condition.wait_for(lambda:self.next>=idx,timeout):
                raise TimeoutError('earlier frame missing')
            if self.entered or self.next!=idx:
                raise ValueError('frame repeated')
            self.entered=True

    def leave(self,idx):
        with self.condition:
            if not self.entered or idx!=self.next:
                raise ValueError('not your turn')
            self.entered=False
            self.next+=1
            self.condition.notify_all()


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as fp:
        json.dump(timeline(),fp)
