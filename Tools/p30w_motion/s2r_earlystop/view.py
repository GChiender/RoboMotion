"""Build a self-contained comparison page from stored panel and gyro records."""
from base64 import b64encode
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

SCENES = {
    'normal': ('三站正常', 2, '三站均为正常面板，作为同站像素参照。'),
    'red1': ('首站红灯', 1, '第一站已亮红灯，后续站点没有采样。'),
    'red3': ('末站红灯', 3, '前两站正常，第三站亮红灯。'),
    'occluded': ('遮挡', 2, '故障灯被遮住。无法辨读仅说明需要复核。'),
    'falsegreen': ('假绿干扰', 2, '真实灯区被遮挡，另有一个绿色亮点。'),
    'both': ('双灯亮起', 2, '红绿灯同时亮起。拒签不代表已识别出故障。'),
    'damage': ('图像破损', 2, '注入横向黑条，站点设定仍为正常。'),
    'stuck': ('卡在绿灯', 2, '实际故障。图像与本图正常任务第二站完全相同，与本次第一站不同。'),
    'replay': ('故障重放', 2, '实际故障，第二站逐字节重复第一站的正常图像。'),
    'identical': ('正常同图', 2, '实际正常，第二站也重复第一站的图像。与故障重放的画面相同。')
}
SITES = ('V901', 'V905')
RULES = ('base', 'guard')


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(blob, digest):
    require(sha256(blob).hexdigest() == digest, 'digest mismatch')
    return blob


def verdict(expected, signed):
    require(expected in ('normal', 'alarm') and type(signed) is bool, 'label')
    if expected == 'alarm':
        return '故障误签' if signed else '故障拒签'
    return '正常签收' if signed else '正常拒签'


def receipt(check, journal, replies):
    """Signed requires both consumption and a positive reply for the same action."""
    action, pred = check['action_id'], check['predicted']
    notes = [x for x in journal if x['action'] == action]
    reply = [x for x in replies if x['id'] == action and x['accepted'] is True]
    require(notes and notes[0]['ms'] == check['ms'], 'observation time')
    step = notes[0]['step']
    if pred == 'normal':
        require([x['kind'] for x in notes] == ['normal', 'consumed'] and
                len(reply) == 1 and reply[0]['index'] == notes[1]['step'] == step and
                notes[1]['ms'] == reply[0]['ms'] >= check['ms'], 'unsigned normal')
        signed, reason = notes[1]['ms'], ''
    else:
        require(len(notes) == 1 and notes[0]['kind'] == 'review' and not reply and
                pred in ('alarm', 'unknown') and notes[0]['reason'] ==
                ('panel_alarm' if pred == 'alarm' else 'panel_unreadable'), 'review mismatch')
        signed, reason = None, notes[0]['reason']
    return dict(station=check['station'], expected=check['expected'], predicted=pred,
                result=verdict(check['expected'], signed is not None), ms=check['ms'],
                signed=signed, reason=reason, action=action, step=step)


def read_task(path, batch, site, images):
    meta = json.loads((path/'case.json').read_bytes())
    require(meta['site'] == site and meta['fixture'] == 'external:'+batch and
            meta['name'] == site+'_sr9_flat_clean' and meta['folder'] == path.name, 'task')
    folder = path/meta['name']
    review = json.loads(checked((folder/'review.json').read_bytes(), meta['decision']))
    journal = checked((path/'panel.jsonl').read_bytes(), meta['panel'])
    start, *notes = [json.loads(line) for line in journal.splitlines()]
    require(start['kind'] == 'started' and review['layout'] == site, 'journal')
    checks, replies = review['checks'], review['replies']
    require(1 <= len(checks) == len(meta['lights']) <= 3 and
            len(list(folder.glob('station*.png'))) == len(checks) and
            sum(x['accepted'] is True for x in replies) == meta['acks'], 'coverage')
    stations = []
    for i, (check, digest) in enumerate(zip(checks, meta['lights']), 1):
        require(check['station'] == i, 'station order')
        photo = checked((folder/f'station{i}.png').read_bytes(), digest)
        require(photo[:8] == b'\x89PNG\r\n\x1a\n', 'invalid photo')
        images[digest] = b64encode(photo).decode('ascii')
        stations.append(dict(receipt(check, notes, replies), digest=digest))
    require([n['action'] for n in notes] == [r['action'] for r in stations
            for _ in range(1 if r['signed'] is None else 2)], 'unpaired notes')
    done = stations[-1]['signed'] is not None
    require(all(r['signed'] is not None for r in stations[:-1]) and
            (meta['outcome'] == 'COMPLETED' and len(stations) == 3 and meta['acks'] == meta['n']
             if done else meta['outcome'] == 'REVIEW' and meta['end'] == stations[-1]['reason']),
            'completion')
    scene = batch.split('_')[1]
    focus = SCENES[scene][1]
    require(focus <= len(stations), 'fixture missing')
    return dict(site=site, rule=batch.split('_')[0], mode=meta['mode'], scene=scene,
                ms=meta['ms'], acks=meta['acks'], steps=meta['n'], outcome=meta['outcome'],
                reason=meta['end'], stations=stations, result=stations[focus-1]['result'],
                decision=meta['decision'], ledger=meta['panel'], trace=meta['npz'])


def read_turn(folder):
    with (folder/'陀螺.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require([x['event'] for x in rows] ==
            ['CL2', 'CL3', 'CR1', 'CR2', 'D1L', 'D1R', 'D2L', 'D2R'], 'turn events')
    for row in rows:
        require(int(row.pop('gyro_ns')) <= int(row.pop('cut_ns')), 'future gyro')
        for key in row.keys()-{'event'}:
            row[key] = float(row[key])
            require(math.isfinite(row[key]), 'turn value')
        for k in ('sr9', 'gyro', 'hold'):
            for span in ('', '_full'):
                err = abs(row[k+span+'_deg']-row['measured'+span+'_deg'])
                require(abs(err-row[k+span+'_abs_deg']) < 1e-10, 'turn error')
    return rows


def collect(root, turn=None):
    root = Path(root).resolve()
    panel = root/'面板'
    spec = json.loads((panel/'设计.json').read_bytes())
    if turn is None:
        turn = (root if (root/'turn').is_dir() else root.parent)/'turn/正式'
    expected = {(r+'_'+s, site) for r in RULES for s in SCENES for site in SITES}
    require(spec['group'] == '面板' and spec['device'] is False and
            len(spec['jobs']) == len(expected) == 40 and
            {(j[0], j[1]) for j in spec['jobs']} == expected, 'manifest')
    tasks, images = {}, {}
    for scene in SCENES:
        for site in SITES:
            for rule in RULES:
                batch = rule+'_'+scene
                paths = list((panel/batch).rglob(site+'_sr9_*_normal/case.json'))
                require(len(paths) == 1, 'incomplete task '+batch+site)
                task = read_task(paths[0].parent, batch, site, images)
                tasks[site+'_'+batch] = task
            a, b = [tasks[site+'_'+r+'_'+scene]['stations'] for r in RULES]
            require(all((x['digest'], x['expected']) == (y['digest'], y['expected'])
                        for x, y in zip(a, b)), 'unequal inputs')
    for site in SITES:
        for rule in RULES:
            def frame(key, i):
                return tasks[site+'_'+rule+'_'+key]['stations'][i-1]['digest']
            require(frame('normal', 2) == frame('stuck', 2) != frame('stuck', 1)
                    and frame('replay', 2) == frame('replay', 1) ==
                    frame('identical', 2) == frame('identical', 1), 'image controls')
    if (panel/'回执.json').exists():
        records = json.loads((panel/'回执.json').read_bytes())
        require(sorted(x['episode'] for x in records) == sorted(spec['jobs']), 'receipt list')
        for record in records:
            batch, site = record['episode'][:2]
            collected = record['rec']['record']['record']
            require(collected['site'] == site and collected['trace'] == tasks[site+'_'+batch]['trace'],
                    'receipt trace')
    return dict(scenes=SCENES, sites={r['site']: r['label'] for r in spec['table']
                                    if r['site'] in SITES}, tasks=tasks,
                images=images, turn=read_turn(Path(turn)))


def embed(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')


def render(root, turn=None):
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    return template.replace('__DATA__', embed(collect(root, turn)))
