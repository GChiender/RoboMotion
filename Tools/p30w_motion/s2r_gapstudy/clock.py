"""A single window is issued after each observed long gap, never across connections."""
from statistics import median_low

MS = 1_000_000
KEYS = ('ordinal', 'previous_board', 'previous_host')
WINDOWS = {'ordinal': (0, 1), 'previous_board': (MS, 4*MS), 'previous_host': (MS, 4*MS)}
CADENCE = {'imu': 5, 'state': 2, 'target': 2}


def score(anchors, truth, last, step, radius):
    """Chronological one-to-one matching. Last packet cannot be tested as a gap start."""
    if (radius < 0 or step <= radius or sorted(set(truth)) != truth or
            sorted(set(anchors)) != anchors or not set(anchors) <= set(truth) or
            (truth and truth[-1] > last)):
        raise ValueError('events')
    windows = iter(a + step for a in anchors)
    due = next(windows, None)
    pairs = []
    for value in truth:
        while due is not None and due + radius < value:
            pairs.append((due, None, 'false'))
            due = next(windows, None)
        if due is not None and value >= due - radius:
            pairs.append((due, value, 'hit'))
            due = next(windows, None)
        else:
            pairs.append((None, value, 'cold' if not anchors or value <= anchors[0] else 'miss'))
    while due is not None:
        pairs.append((due, None, 'cut' if due + radius >= last else 'false'))
        due = next(windows, None)
    return pairs


def fit(rows, lane):
    c = [r for r in rows if r['span']=='C1' and r['channel']==lane and r['board_gap'] > 10*MS]
    return {key: median_low([b[key]-a[key] for a,b in zip(c,c[1:])]) for key in KEYS}


def duplicates(packets):
    return sum(a == b for a,b in zip(packets, packets[1:]))


def overlap(a,b):
    return max(0,min(a[1],b[1])-max(a[0],b[0]))

def prewarning(model, lane, anchor, packet, candidate):
    """Alarm index from the previous observation. The forecast must precede the next event."""
    due = anchor['ordinal']-1+model['ordinal']
    expected = due - 100//CADENCE[lane]
    if (packet['warning_at_ordinal']!=expected or
            not anchor['board'] < packet['warning_board'] < candidate['previous_board'] or
            not anchor['host'] < packet['warning_host'] < candidate['previous_host']):
        raise ValueError('invalid alert timestamp')
    return due
