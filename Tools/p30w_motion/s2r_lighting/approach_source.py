"""Pin the nine read-only trace bundles separately from parent summary tables."""
from pathlib import Path
import json
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT/'unit_tests/task_p30w_s2r_lighting/approach'
NEW = HERE.parent/'main'
VERSIONS = {'base': ROOT/'unit_tests/task_p30w_s2r_scenecam/main', 'lit': NEW, 'shift': NEW/'改线'}
CASES = [('W105', '单穿', 23), ('W112', '单穿', 31), ('W112', '空场', 37)]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def trace(arm, site, group):
    p, = (VERSIONS[arm]/group).rglob(site+'_sr9_flat_clean/trace.npz')
    return p


def evidence():
    pins = {}
    for site, group, _ in CASES:
        for arm, home in VERSIONS.items():
            p = trace(arm, site, group)
            d = p.parent.parent
            files = [home/group/'设计.json', p, p.with_name('review.json'), p.with_name('station3.png')]
            files += [d/f for f in ['case.json', 'panel.jsonl', 'monitor.json', 'monitor.npz', 'hold.npz', 'async.npz']]
            for f in files:
                if f.resolve() != f:
                    raise ValueError('unexpected link')
                pins[f.relative_to(ROOT).as_posix()] = sha(f)
    return pins


if __name__ == '__main__' and sys.argv[1:] == ['freeze']:
    pins = evidence()
    with (HERE/'依据.json').open('x') as f:
        json.dump(pins, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print(len(pins))
