"""Rebuild the offline C-session timing report from its two verified tables."""
import csv
import json
import math
from pathlib import Path


METRICS = ('real_motion_ms sim_motion_ms real_target_ms sim_target_ms '
           'events paired real_hits base_hits delay_hits real_p50_ms base_p50_ms delay_p50_ms '
           'base_mae_ms delay_mae_ms null_hits free_rmse').split()
SUMMARY = 'clips axes events paired base_mae_ms delay_mae_ms null_hits'.split()


def render(root: Path) -> str:
    folder = root / '验证'
    with (folder / '轴表.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    raw = json.loads((folder / '汇总.json').read_text(encoding='utf-8-sig'))
    summary = {key: raw[key] for key in SUMMARY}
    clips = {r['clip'] for r in rows}
    pairs = {(r['clip'], r['axis']) for r in rows}
    if (not all(clips) or len(clips) != 8 or len(rows) != 32 or
            pairs != {(clip, axis) for clip in clips for axis in ('FL', 'FR', 'RL', 'RR')} or
            summary['clips'] != len(clips) or summary['axes'] != len(rows)):
        raise ValueError('需 8 段实录，每段四个轮位各一次，汇总须与轴表一致')
    data = []
    for row in rows:
        record = {key: row[key] for key in ('clip', 'axis', 'real_phase', 'sim_phase')}
        for key in METRICS:
            value = row.get('paired', '') if key == 'paired' else row[key]
            record[key] = None if value == '' else float(value)
            if record[key] is not None and not math.isfinite(record[key]):
                raise ValueError(f'{key} 非有限数值')
        data.append(record)
    for key in ('events', 'paired', 'null_hits'):
        if all(r[key] is not None for r in data) and sum(r[key] for r in data) != summary[key]:
            raise ValueError(f'{key} 汇总与轴表不符')
    payload = json.dumps([data, summary], ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('view.html').read_text(encoding='utf-8')
    return template.replace('@@DATA@@', payload.replace('<', r'\u003c'))
