"""Pairwise offline report for the sealed candidate, with separate synthetic archive accounting."""
import json
from pathlib import Path
import sys
from . import guard_source as gs, guard_probe as gp, guard_sim as sim
from .real_run import emit


def effect(rows):
    if any((a and b != a) or (c and d != c) for a, b, c, d in rows):
        raise ValueError('changed nonzero')
    both = [(c, d) for _, b, c, d in rows if b == 0]
    z = dict(n=len(rows), base_alarm=sum(a == 1 for a, _, _, _ in rows),
             base_invalid=sum(a == 2 for a, _, _, _ in rows),
             base_extra=sum(a != b for a, b, _, _ in rows), base_clear=len(both),
             overlay_old2=sum(c == 2 for c, _ in both), extra2=sum(c != d for c, d in both),
             candidate2=sum(d == 2 for _, d in both), miss=sum(d == 0 for _, d in both),
             alarm=sum(d == 1 for _, d in both), all_old1=sum(c == 1 for _, _, c, _ in rows),
             all_old2=sum(c == 2 for _, _, c, _ in rows), all_extra=sum(c != d for _, _, c, d in rows))
    if z['base_clear'] != z['miss'] + z['alarm'] + z['candidate2']:
        raise ValueError('accounting')
    return z


def count(block):
    cases = [x for x in block if x['added']]
    return dict(n=len(block), old0=sum(x['old'] == 0 for x in block),
                old1=sum(x['old'] == 1 for x in block), old2=sum(x['old'] == 2 for x in block),
                extra=len(cases), new2=sum(x['candidate'] == 2 for x in block),
                probed=sum(x['probe'] for x in block), net_base=sum(
                    x['probe'] and x['candidate'] == 0 for x in block))


def history(items):
    result = []
    for r in sorted(items, key=lambda x: (x['event'][0], x['camera'], x['seq'])):
        if r['candidate'] == 0:
            continue
        key = (r['event'][0] if r['event'].startswith('D') else r['event'], r['camera'],
               'added' if r['added'] else r['reason'])
        seq, t = r['seq'], r['board_ns']
        if (result and key == last and seq == result[-1]['end_seq'] + 1
                and 0 < t - result[-1]['end_ns'] <= 150_000_000):
            z = result[-1]
            z.update(n=z['n']+1, end_seq=seq, end_ns=t, span_ms=(t-z['start_ns'])/1e6)
        else:
            result.append(dict(group=key[0], camera=key[1], reason=key[2], start_seq=seq, end_seq=seq,
                               start_ns=t, end_ns=t, n=1, span_ms=0))
        last = key
    if sum(z['n'] for z in result) != sum(r['candidate'] != 0 for r in items):
        raise ValueError('history accounting')
    return result


def main(folder):
    expected = gs.check()
    if json.loads(json.dumps(gs.develop())) != expected:
        raise ValueError('freeze mismatch')
    data = gp.dispatch()
    items = [r for r, _ in data]
    groups = []
    probes = []
    for group in ['C', 'D', 'D0', 'D1', 'D2', 'Dother']:
        subset = [(r, p) for r, p in data if r['event'].startswith(group)]
        for camera in ['video0', 'video2', 'both']:
            block = [r for r, _ in subset if camera in ('both', r['camera'])]
            groups.append(dict(group=group, camera=camera, **count(block)))
        kinds = gs.DEV if group == 'C' else gs.DEV + gp.TEST
        for pattern in kinds:
            for side in ('l', 'r', 'both'):
                cases = [(r['old'], r['candidate'], a, b) for r, p in subset
                         for k, edge, a, b in p if k == pattern and side in ('both', edge)]
                probes.append(dict(group=group, kind=pattern, side=side, **effect(cases)))
    old = sim.collect()
    folder.mkdir(exist_ok=False)
    for name, rows in [('逐帧', items), ('实录', groups), ('片段', history(items)), ('探针', probes), ('仿真', old)]:
        emit(folder, name+'.csv', rows)
        print(name, len(rows), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
