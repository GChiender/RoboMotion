"""Sequence frozen MuJoCo missions. No device, shell command or network provider is selectable."""
import json
import re
import subprocess
import sys

from . import agent


def preflight(group, site):
    mission, = agent.inspect(group, site)['missions']
    root=agent.BASE if group.startswith("驻停") else agent.OLD
    names=root/'核验'
    g=group[2:]
    signed=names/(g+'签收.csv')
    manifest=agent.load(names/(g+'.json'))
    agent.require(agent.sha(signed)==manifest['files'][signed.name],'station ledger')
    votes=[v for v in agent.rating.read(signed) if v['site']==site]
    for v in votes:
        agent.require(v['batch']==mission['batch'] and v['trace']==mission['trace'],'different station run')
    return dict(mission, group=group,expected_votes=votes)


def simulate(group, site):
    result = subprocess.run(
        [sys.executable, '-B', '-m', 's2r_still.agent', 'run', group, site],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True, text=True)
    return json.loads(result.stdout.splitlines()[-1])


def schedule(jobs, inspect=preflight, execute=simulate):
    if not 0 < len(jobs) <= 96 or len(set(jobs)) != len(jobs):
        raise ValueError('expected distinct simulation requests')
    planned = []
    for name in jobs:
        if not re.fullmatch(r'((?:改线|驻停)(?:空场|单穿|后向))/W1(?:0[1-9]|[12][0-9]|3[0-2])', name):
            raise ValueError('invalid group or map')
        group, site = name.split('/')
        expected = inspect(group, site)
        if (expected['device'] is not False or expected['authorized'] is not False or
                (expected['group'], expected['site']) != (group, site)):
            raise ValueError('mismatched plan')
        planned.append(expected)

    report = dict(state='REVIEW', runs=[], remaining=list(jobs), device=False, authorized=False,
                  scope='simulation_only', deployment='REVIEW')
    for job, expected in zip(jobs, planned, strict=True):
        try:
            r = execute(expected['group'], expected['site'])
            photos = r['receipts']
            ledger = expected['expected_votes']
            matched = ([agent.stringify(p) for p in photos]==ledger and r['reproduced'] is True and r['device'] is False and r['authorized'] is False
                       and all(r.get(k) == v for k,v in expected.items() if k!='expected_votes'))
            approved = (matched and r['patrol_ok'] is True and
                        sorted(p['station'] for p in photos if p['accepted']==1) == [1,2,3]
                        and len(photos)==3)
            row = dict(job=job, matched=matched, passed=approved, trace=expected['trace'],
                       evidence=r if matched else None)
        except Exception as exc:
            row = dict(job=job, matched=False, passed=False, error=type(exc).__name__)
        report['runs'].append(row)
        report['remaining'].pop(0)
        if not row['passed']:
            return report
    report['state'] = 'COMPLETED'
    return report


if __name__ == '__main__':
    result = schedule(sys.argv[1:])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    sys.exit(0 if result['state'] == 'COMPLETED' else 3)
