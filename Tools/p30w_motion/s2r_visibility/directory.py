"""List and reproduce a fixed, offline mission by its site ID."""
import csv
import hashlib
import os
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3
import sys

DB = Path(__file__).resolve().parents[3] / "unit_tests/task_p30w_s2r_visibility/main/巡检.sqlite3"
DIGEST = 'a6839e4b2b79a232e5eb343dc3f0975905ea407dc0592625a11bafe497a75c7b'


@lru_cache(maxsize=1)
def read():
    with DB.open('rb') as fp:
        if hashlib.file_digest(fp, 'sha256').hexdigest()!=DIGEST:
            raise ValueError('database changed')
    with closing(sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.row_factory = sqlite3.Row
        return tuple(dict(r) for r in db.execute("""
            SELECT l.site, l.label, l.family, l.width AS width_m, l.height AS height_m, l.boxes,
                   CASE WHEN b.site IS NULL THEN '历史巡检' ELSE '横穿对照' END AS series,
                   b.kind, b.provider AS crossing_provider,
                   b.strict AS base_complete, b.clean AS base_clean, b.overlap_ms AS base_overlap_ms,
                   c.strict AS mask_complete, c.clean AS mask_clean, c.overlap_ms AS mask_overlap_ms,
                   c.empty_stop AS mask_empty_stop, l.grid_cm, l.source
            FROM m_layouts l
            LEFT JOIN visibility_runs b ON b.site=l.site AND b.arm='base'
            LEFT JOIN visibility_runs c ON c.site=l.site AND c.arm='mask'
            ORDER BY substr(l.site,1,1), CAST(substr(l.site,2) AS INTEGER)"""))


def launch(site):
    if not any(site==r['site'] for r in read()):
        raise ValueError('地图编号不在已核验的 200 张地图中')
    if site.startswith('M'):
        return [sys.executable, '-B', '-m', 's2r_visibility.single', site, 'base']
    return [sys.executable, '-B', '-m', 's2r_arrival.patrol', site, '混合架构', '接近校时']


if __name__=='__main__':
    if sys.argv[1:]==['list']:
        rows=read()
        writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    elif len(sys.argv)==3 and sys.argv[1]=='patrol':
        try:
            args=launch(sys.argv[2])
        except ValueError as e:
            raise SystemExit(str(e))
        os.execv(sys.executable,args)
    else:
        raise SystemExit('rerun.sh list | patrol MAP_ID')
