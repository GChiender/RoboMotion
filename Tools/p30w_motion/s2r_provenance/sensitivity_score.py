"""Aggregate the first decision per rollout, never count a veto before the fault."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from .sensitivity_run import check, read, save


def group(data, names):
    result = defaultdict(list)
    for row in data:
        result[tuple(row[k] for k in names)].append(row)
    return result


def count(rows):
    outcomes = Counter(r['outcome'] for r in rows)
    return {s:outcomes[s] for s in ('early','blind','caught','late','miss')}


def run(root):
    names = ['px','quantum_mm','bias_x_mm','threshold_mm']
    nominal = group(read(root/'正常.csv'), names)
    fault = group(read(root/'故障.csv'), names)
    check(len(nominal)==72 and nominal.keys()==fault.keys(), 'grid')
    rows = []
    details = []
    for key, clean in nominal.items():
        data = fault[key]
        check(len(clean)==80 and len(data)==128, 'coverage')
        row = dict(zip(names,key))
        rows.append(dict(row, clean_veto=sum(v['outcome']=='veto' for v in clean),
                         invalid_first=sum(v['reason']=='stereo_invalid' for v in clean),
                         **count(data)))
        if key[:3] == ('0.1','1.0','0'):
            for (site, model), subset in group(data, ['site','model']).items():
                check(len(set(t['seed'] for t in subset))==32, 'seeds')
                ref = next(t for t in read(root/'轨迹.csv')
                           if t['site']==site and t['model']==model and t['onset'])
                lead = [int(ref['release'])-int(t['alarm_ms']) for t in subset]
                details.append(dict(row, site=site, model=model, **count(subset),
                                    lead_min_ms=min(lead), lead_median_ms=np.median(lead),
                                    lead_max_ms=max(lead)))
    save(root/'条件汇总.csv', rows)
    save(root/'恢复前拦截.csv', details)


if __name__=='__main__':
    run(Path(sys.argv[1]))
