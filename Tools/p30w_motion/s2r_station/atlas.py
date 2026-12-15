"""Standalone view. Keep route pairs separate from the contact intervention trials."""
from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parents[3] / 'unit_tests/task_p30w_s2r_station/main'
CASES = ('ok', 'absent', 'trip', 'stale', 'copy', 'late', 'red', 'common')


def data(folder):
    root = Path(folder)

    def rows(name):
        with (root / (name + '.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    maps = json.loads((root / '路线.json').read_text())
    if len(maps) != 32 or len({x['layout']['id'] for x in maps}) != 32:
        raise ValueError('map coverage')
    for m in maps:
        hashes = [m['pair'][k] for k in ('baseline', 'extended')]
        if [x['hash'] for x in m['runs']] != hashes or [s['variant'] for s in m['stops']] != ['原路', '延长']:
            raise ValueError('route identity')

    def key(x):
        return '/'.join(x[c] for c in ('site', 'provider', 'event'))

    cases = {}
    runs = rows('接点运行')
    shots = rows('逐站接点')
    pairs = rows('架构配对')
    for row in rows('逐项签收'):
        k = key(row)
        run, = [x for x in runs if key(x) == k]
        pair, = [x for x in pairs if x['site'] == row['site'] and x['event'] == row['event']]
        steps = sorted([x for x in shots if key(x) == k], key=lambda x: int(x['station']))
        if (k in cases or row['trace'] != run['trace'] or run['device'] != '0'
                or [int(x['station']) for x in steps] != list(range(1, int(row['observed'])+1))):
            raise ValueError('trial identity')
        same = all(pair['same_'+field] == '1' for field in ('plan','state','images','panel','status'))
        fields = {field: run[field] for field in ('end_ms', 'attempts', 'fallback')}
        cases[k] = dict(row, **fields, steps=steps, same=same)
    if (set(cases) != {f'{s}/{m}/{e}' for s in ('K601', 'K614') for m in ('hybrid', 'gpt') for e in CASES}
            or len(runs) != 32 or len(pairs) != 16 or len(shots) != sum(len(x['steps']) for x in cases.values())):
        raise ValueError('contact coverage')
    return dict(maps=maps, cases=cases)


def render(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_name('view.html').read_text(encoding='utf-8')
    return template.replace('@@RECORD@@', raw.replace('<', r'\u003c'))


if __name__ == '__main__':
    (HERE/'逐站复核.html').write_text(render(data(HERE/'复核')), encoding='utf-8')
