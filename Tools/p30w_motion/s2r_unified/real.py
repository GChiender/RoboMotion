"""Per-side six-sample suffix. Signatures are supplied by the receiver."""
def period(last):
    if len(last) < 6:
        return 0
    six = last[-6:]
    return next((k for k in (1, 2, 3) if six[k:] == six[:-k]), 0)


class Content:
    """One object per stream. This layer reports evidence only."""
    def __init__(self):
        self.last = []
        self.prev = None

    def add(self, seq, stamps, signatures):
        if len(stamps) != 2 or len(signatures) != 2:
            raise ValueError("two timestamped cameras required")
        if self.prev is not None:
            prior, ts = self.prev
            if prior + 1 != seq or any(not 0 < t - u < 150_000_000 for t,u in zip(stamps,ts)):
                self.last.clear()
        self.prev = seq, tuple(stamps)
        self.last = (self.last + [signatures])[-6:]
        return tuple(period(lane) for lane in zip(*self.last))


def extras(old_windows, states, usable, size=21):
    """Choose eight new quiet windows and up to eight transitions, excluding past drills."""
    used = set()
    for i in old_windows:
        span = range(i, i + size)
        if used.intersection(span):
            raise ValueError('overlapping development windows')
        used.update(span)
    chosen = {'mixed': [], 'quiet': []}
    for i in range(len(states) - size + 1):
        j = i + size
        span = range(i, j)
        if used.intersection(span) or not all(usable[i+1:j]):
            continue
        group = set(states[i+2:j])
        if group & {'gap', 'unknown'}:
            continue
        key = 'quiet' if group == {'quiet'} else 'mixed'
        if key == 'mixed' and len(group) == 1:
            continue
        if len(chosen[key]) < 8:
            used.update(span)
            chosen[key].append(i)
    return sorted((i, k) for k, seqs in chosen.items() for i in seqs)
