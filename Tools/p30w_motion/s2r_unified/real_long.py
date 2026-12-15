"""Additional 4..8 lag comparison with three corresponding equal frames."""
from .real import period


def extended(history):
    short = period(history)
    if short:
        return short
    for lag in range(4,9):
        if len(history)>=lag+3 and history[-3:]==history[-lag-3:-lag]:
            return lag
    return 0


class Streams:
    """Measure both criteria from the same suffix, break on either timestamp gap."""
    def __init__(self):
        self.histories = [[], []]
        self.previous = None

    def update(self, seq, times, pair):
        if len(pair)!=2 or len(times)!=2:
            raise ValueError('missing side')
        if self.previous:
            old, stamps = self.previous
            if old + 1 != seq or any(not 0<t-s<150_000_000 for t,s in zip(times,stamps)):
                self.histories = [[], []]
        self.previous = seq, tuple(times)
        for buf, image in zip(self.histories,pair):
            buf.append(image)
            if len(buf)>11:
                buf.pop(0)
        return tuple(extended(buf) for buf in self.histories)
