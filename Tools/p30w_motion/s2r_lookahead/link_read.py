"""Inspect a preserved interruption and the original adapter's response. Read-only."""
import json
from pathlib import Path
import sys

from .link_check import q,CASES,design,per_site


def show(src,site,case):
    q.need(site in q.SITES and case in CASES[1:],'unknown site or phase')
    cfg=json.loads((src/'设计.json').read_bytes())
    records=cfg.pop('bundles')
    q.need(cfg==design() and len(records)==128,'input drift')
    start=4*q.SITES.index(site)
    args=(src,cfg['maps'][site],cfg['routes'][site],cfg['nominal_hash'][site],records[start:start+4])
    row,fault,_=per_site(args)[CASES.index(case)]
    q.need(row['verified'] and fault['restored_locked'] and row['status']=='REVIEW','unverified record')
    return dict(site=site,case=case,status='REVIEW',device=False,offline=True,motion_allowed=False,
                cursor=fault['durable_cursor'],unresolved_action=fault['durable_active'],
                adapter_duplicate_cursor=fault['duplicate_cursor'],adapter_consistent=row['adapter_consistent'],
                restart_action_id_ok=fault['restart_action_id_ok'],remaining_actions=fault['remaining_actions'],
                remaining_plan_m=fault['remaining_plan_m'],source=row['source'])


if __name__=='__main__':
    print(json.dumps(show(Path(sys.argv[1]),*sys.argv[2:]),ensure_ascii=False,indent=2))
