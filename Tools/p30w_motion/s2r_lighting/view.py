"""Static lighting sensitivity review. Reads one board, with no solver or device dependency."""
from base64 import b64decode
from binascii import Error
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

GROUPS = ('空场', '单穿', '后向')
LENSES = ('前摄', '后摄')
VARIANTS = ('old', 'lit', 'cover')
ROWS = ((6, 47), (14, 39), (22, 31))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def probe(raw):
    """Independent RGB recount in classifier order. Full-column stats are diagnostic only."""
    need(raw.shape == (54, 96, 3) and raw.dtype == np.uint8, 'RGB shape')
    r, g, b = raw.transpose(2, 0, 1)
    dim = 3 * int((r >= 45).sum()) < r.size
    red = int(((r > 165) & (g < 94) & (b < 94)).sum())
    edges = np.stack((raw[:, :12], raw[:, -12:])).astype(np.int16)
    dark = ((edges < 45).all(axis=3).sum(axis=1) * 5 > 54 * 4).all(axis=1)
    diffs = np.stack([abs(edges[:, a]-edges[:, c]).max(axis=-1) for a, c in ROWS], axis=-1)
    span = np.ptp(edges, axis=1).max(axis=-1)
    counts = (diffs.max(axis=-1) <= 18).sum(axis=-1).tolist()
    if dim:
        code, cause = 2, '整幅偏暗'
    elif red >= 9:
        code, cause = 1, '红标命中'
    elif dark.any():
        code, cause = 2, '侧边暗列'
    elif max(counts) >= 10:
        code, cause = 2, '六行平坦'
    else:
        code, cause = 0, '未触发'
    return dict(code=code, cause=cause, counts=counts, red=red, dark=dark.tolist(), diffs=diffs.tolist(),
                span=span.tolist(), full=(span <= 18).sum(axis=-1).tolist(), pixels=sha256(raw.tobytes()).hexdigest())


def verdict(scores):
    done, passed = scores['complete'], scores['qualified']
    need(done in (0, 1) and passed in (0, 1) and passed <= done, 'verdict')
    return '筛查通过' if passed else '完成未过' if done else '未完成'


def outcome(scores):
    status = verdict(scores)
    need((scores['reason'] == 'complete') == bool(scores['complete']), 'reason')
    p = {k: scores[k] for k in ('complete', 'qualified', 'reason', 'restarts', 'unknown',
                                 'frames', 'end_ms', 'panels', 'extra', 'wait_ms', 'terminal')}
    need(all(isinstance(x, int) and x >= 0 for k, x in p.items() if k != 'reason'), 'negative metrics')
    need(p['frames'] == 1 + p['end_ms']//100 and p['unknown'] <= 2*p['frames'], 'frame count')
    need(p['panels'] <= 3 and (not p['complete'] or p['panels'] == 3), 'station count')
    need(p['extra'] <= p['restarts'] and p['extra']+p['terminal'] <= p['unknown']
         and bool(p['extra']) == bool(p['wait_ms']) and p['wait_ms'] <= p['end_ms']
         and p['terminal'] <= 1-p['complete'], 'inconsistent stops')
    return dict(p, status=status)


def decode(base64, expected, images):
    try:
        data = b64decode(base64, validate=True)
        digest = sha256(data).hexdigest()
        with Image.open(BytesIO(data)) as im:
            need(im.format == 'PNG' and im.size == (96, 54) and im.mode == 'RGB', 'bad PNG')
            im.verify()
        with Image.open(BytesIO(data)) as im:
            pixels = np.asarray(im)
    except (Error, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError('invalid PNG') from exc
    diagnostic = probe(pixels)
    need(diagnostic['code'] == expected, 'vote mismatch')
    images[digest] = base64
    return pixels, dict(diagnostic, image=digest)


def sample_row(r, images):
    cam, slot, stamp = r['cam'], r['slot_ms'], r['stamp_ms']
    need(all(type(x) is int for x in (cam, slot, stamp)), 'exposure type')
    need(cam in (0, 1) and slot >= 0 and slot % 100 == 0 and stamp == slot-4*cam, 'exposure')
    need(r['link'] in ('start','during','terminal_start','terminal_repeat','unlinked'), 'link')
    parsed = {k:r[k] for k in ('site','group','link','id')}
    parsed.update(cam=cam, slot_ms=slot, stamp_ms=stamp)
    previous = None
    for name in VARIANTS:
        need(type(r[name+'_vote']) is int, 'vote type')
        pixels, detail = decode(r[name], r[name+'_vote'], images)
        if previous is not None:
            detail['changed'] = int(np.any(previous != pixels, axis=2).sum())
            detail['mae'] = float(np.abs(previous.astype(np.int16)-pixels).mean())
        if name == 'cover':
            side = 0 if parsed['old']['counts'][0] >= 10 else 84
            reference = previous.copy()
            reference[:, side:side+12] = 12
            need(np.array_equal(reference, pixels), 'cover pixels')
            parsed['side'] = int(side == 84)
        previous = pixels
        parsed[name] = detail
    need(parsed['old']['cause'] == '六行平坦', 'not an invalid texture sample')
    return parsed


def prepare(data):
    runs, examples, images, keys, ids = {}, [], {}, set(), set()
    for r in data['runs']:
        group, site = r['group'], r['site']
        need(re.fullmatch('W[0-9]{3}', site) and group in GROUPS, 'bad index')
        modes = runs.setdefault(site, {})
        need(group not in modes, 'duplicate task')
        modes[group] = dict(site=site, group=group, old=outcome(r['old']), lit=outcome(r['lit']), samples=[])
    for r in data['samples']:
        group, site = r['group'], r['site']
        need(group in runs.get(site, {}), 'unknown task')
        task = runs[site][group]
        row = sample_row(r, images)
        key = (group, site, row['slot_ms'], row['cam'])
        need(key not in keys and row['id'] not in ids, 'duplicate sample')
        need(row['slot_ms'] <= task['old']['end_ms'], 'after end')
        keys.add(key)
        ids.add(row['id'])
        task['samples'].append(len(examples))
        examples.append(row)
    need(examples, 'no diagnostic images')
    for modes in runs.values():
        for r in modes.values():
            need(r['old']['unknown'] == len(r['samples']), 'incomplete sample coverage')
            links = [examples[j]['link'] for j in r['samples']]
            need(links.count('start') == r['old']['extra'] and
                 links.count('terminal_start') == r['old']['terminal'], 'stop link')
    return dict(tasks=runs, variants=VARIANTS, samples=examples, images=images, groups=GROUPS,
                rows=ROWS, lenses=LENSES)


def embed(data):
    return json.dumps(data, separators=(',', ':'), ensure_ascii=False, sort_keys=True,
                      allow_nan=False).replace('<', r'\u003c')


def render(root):
    raw = (Path(root)/'看板.json').read_bytes()
    db = prepare(json.loads(raw))
    db['source'] = sha256(raw).hexdigest()
    page = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    need(page.count('__DATA__') == 1, 'template')
    return page.replace('__DATA__', embed(db))
