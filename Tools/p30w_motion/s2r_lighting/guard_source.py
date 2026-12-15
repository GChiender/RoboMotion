"""Development and D catalog. Evaluate the C thresholds before reading any D image."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from s2r_visibility.stamp_data import CLOCKS, jsonl
from s2r_reserve import cam_source as src
from s2r_scenecam.edge_eval import diagnose
from . import guard_eval as ge
from .real_run import read_one
from .real_eval import alter

HOME = Path(__file__).resolve().parents[3] / 'unit_tests/task_p30w_s2r_lighting/guard'
DEV = ('partial', 'stripe', 'ramp')


def prior():
    path = src.OLD / '原帧.csv'
    if src.sha(path) != src.SOURCES[path.name]:
        raise ValueError('prior windows')
    return src.load(path)


def dev_one(row):
    a = read_one(row)
    if diagnose(a)['vote']:
        return [], []
    changed = [alter(a, kind, side) for kind in DEV for side in 'lr']
    return [ge.score(a)], [ge.score(b) for b in changed if diagnose(b)['vote'] == 0]


def develop():
    rows = [r for r in prior() if r['event'][0] == 'C']
    if len(rows) != 485:
        raise ValueError('C')
    with ThreadPoolExecutor(3) as pool:
        stats = list(pool.map(dev_one, rows))
    orig = [x for a, _ in stats for x in a]
    modified = [x for _, b in stats for x in b]
    cuts = [dict(cut=k, base_new=sum(x >= k for x in orig), overlay_new=sum(x >= k for x in modified))
            for k in ge.OPTIONS]
    return dict(n=len(rows), base_clear=len(orig), overlay_clear=len(modified),
                cases=DEV, counts=cuts, chosen=ge.choose(stats), guard_sha256=src.sha(Path(ge.__file__)),
                C_catalog_sha256=src.SOURCES['原帧.csv'])


def seal():
    lock = json.dumps(develop(), ensure_ascii=False, indent=2) + '\n'
    with (HOME/'冻结.json').open('x') as f:
        f.write(lock)
    print(lock)


def check():
    expected = json.loads((HOME/'冻结.json').read_text())
    if (src.sha(Path(ge.__file__)) != expected['guard_sha256'] or ge.LIMIT != expected['chosen']):
        raise ValueError('development mismatch')
    return expected


def d_rows():
    check()
    name, digest = CLOCKS['D']
    if src.sha(name) != digest:
        raise ValueError('D catalog')
    labels = {(r['camera'], int(r['seq'])): r for r in prior() if r['event'][0] == 'D'}
    rows = jsonl(name)
    if len(rows) != 10602:
        raise ValueError('D size')
    for i, r in enumerate(rows):
        if r['seq'] != i//2 or r['camera'] != src.CAMS[i%2]:
            raise ValueError('D sequence')
        window = labels.pop((r['camera'], r['seq']), None)
        if window and window['sha256'] != r['sha256']:
            raise ValueError('D overlap')
        r['event'] = window['event'] if window else 'Dother'
    if labels:
        raise ValueError('window coverage')
    return rows


if __name__ == '__main__':
    if sys.argv[1:] == ['develop']:
        print(develop())
    elif sys.argv[1:] == ['freeze']:
        seal()
    else:
        raise ValueError('mode')
