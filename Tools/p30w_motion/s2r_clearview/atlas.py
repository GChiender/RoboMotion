"""Read-only map and MuJoCo evidence lookup for the P30W historical archive."""
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from zipfile import ZipFile

from numpy.lib import format as npy
from patrol30.mission import BASE
from s2r_frontier.map_verify import normalized
from s2r_recovery.layouts import footprint

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / 'unit_tests/task_p30w_s2r_crossing/main/巡检.sqlite3'
PIN = '09dd37a3fbf4086163cf7ac21801001fd4baa7c2bf203919680156acbd7b9c3e'
BATCHES = ('arrival_runs', 'visibility_runs', 'reserve_runs', 'refuge_runs',
           'sweep_runs', 'coast_runs', 'coasting_runs')
# Views already tie a simulation table to a path and a file digest.
RUNS = ' UNION ALL '.join(
    f"SELECT site,'{batch}' AS batch,strict,reason,signed,"
    f"{'source' if batch == 'arrival_runs' else 'path'} AS source,trace FROM {batch}"
    for batch in BATCHES)
INDEX = f"""
WITH all_runs AS ({RUNS}),
ranked AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY site ORDER BY (strict=1 AND reason='complete' AND signed=3) DESC,
        trace,source,batch
    ) AS choice FROM all_runs
)
SELECT w.site,w.label,w.family,w.grid_cm,w.source AS map_source,f.sha256 AS map_sha256,
       r.batch,r.strict,r.reason,r.signed,r.source,r.trace
FROM coasting_worlds w JOIN ranked r USING(site) JOIN files f ON f.path=w.source
WHERE r.choice=1 ORDER BY w.site
"""
SAME = """
SELECT w.site,w.label,w.family,w.grid_cm,r.model,r.timing,r.surface,r.variant,r.run,
       r.strict,r.reason,r.signed,r.steps,r.tasks,r.end_ms,r.home_mm,r.source,r.trace
FROM arrival_runs r JOIN coasting_worlds w USING(site)
WHERE r.model='sr9' AND r.timing='D' AND r.surface='DW'
  AND r.variant='predict' AND r.run=1
ORDER BY w.site
"""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finished(row):
    complete = row['strict'] == 1 and row['reason'] == 'complete' and row['signed'] == 3
    if 'tasks' in row:
        complete = complete and row['steps'] == row['tasks'] and row['tasks'] > 0
    return int(complete)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def local(source):
    rel = Path(source)
    require(not rel.is_absolute() and '..' not in rel.parts, 'relative source required')
    path = BASE / rel
    require(path.resolve(strict=True) == path and path.is_file(), 'archive path')
    return path


def distinct(rows, fields):
    for key in fields:
        require(len({r[key] for r in rows}) == len(rows), 'repeated ' + key)


def check_shapes(archive):
    """Validate trajectory array headers only. The SHA covers the entire NPZ."""
    n = None
    for key, tail in [('plant', (45,)), ('command', (3,)), ('mit', (16, 6))]:
        with archive.open(key + '.npy') as f:
            require(npy.read_magic(f) == (1, 0), 'NPY version')
            shape, _, dtype = npy.read_array_header_1_0(f)
            if n is None:
                n = shape[0]
            require(n > 0 and shape == (n, *tail) and dtype.kind == 'f', 'invalid ' + key)
    return n


def traces(rows):
    checked = {}
    for row in rows:
        identity = row['source'], row['trace']
        if identity not in checked:
            path = local(row['source'])
            require(digest(path) == row['trace'], 'trajectory SHA ' + row['site'])
            with ZipFile(path) as archive:
                checked[identity] = check_shapes(archive)
        if 'end_ms' in row:
            require(checked[identity] * 20 == row['end_ms'], 'clock ' + row['site'])
    return len(checked)


def geometry(rows):
    maps = {}
    for row in rows:
        key = row['map_source'], row['map_sha256']
        if key not in maps:
            data = local(key[0]).read_bytes()
            require(hashlib.sha256(data).hexdigest() == key[1], 'layout SHA')
            doc = json.loads(data)
            maps[key] = doc.get('sites', doc)
        scene = maps[key][row['site']]
        # Original P01-P48 store the identifier only in the JSON key.
        require(scene.get('id', row['site']) == row['site'] and scene['family'] == row['family']
                and scene['label'] == row['label']
                and footprint(scene) == row['grid_cm'], 'layout mismatch ' + row['site'])
        # Rational strip coordinates in the canonical order defined by map_verify.
        shape = json.dumps(normalized(scene), default=str, separators=(',', ':'))
        row['shape_sha256'] = hashlib.sha256(shape.encode()).hexdigest()
    distinct(rows, ['shape_sha256'])
    return len(maps)


def collect():
    require(digest(DB) == PIN, 'source index SHA')
    with closing(sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA temp_store=MEMORY')
        atlas = [dict(r) for r in db.execute(INDEX)]
        runs = [dict(r) for r in db.execute(SAME)]
        candidates = db.execute("""SELECT count(*) FROM arrival_runs WHERE model='sr9'
            AND timing='D' AND surface='DW' AND variant='predict'""").fetchone()[0]
        same_baseline = [r[0] for r in db.execute("""
            SELECT a.site FROM arrival_runs a JOIN arrival_runs b USING(site,model,timing,surface)
            WHERE a.run=1 AND a.model='sr9' AND a.timing='D' AND a.surface='DW'
              AND a.variant='predict' AND b.variant='baseline' AND a.trace=b.trace ORDER BY a.site
        """)]
    require((len(atlas), len(runs), candidates) == (352, 92, 168), 'scope')
    for rows in (atlas, runs):
        distinct(rows, ['site', 'grid_cm', 'trace'])
        for r in rows:
            r['complete'] = finished(r)
    require({r['grid_cm'] for r in runs} <= {r['grid_cm'] for r in atlas}, 'unknown map')
    sources = geometry(atlas)
    n = traces(atlas + runs)
    union = {}
    for row in atlas + runs:
        owner = union.setdefault(row['trace'], row['site'])
        require(owner == row['site'], 'same trajectory for different maps')
    stats = dict(database_sha256=PIN, geometry_sources=sources, verified_path_hash_pairs=n,
                 distinct_sha256=len(union), same_as_baseline_index=same_baseline,
                 checked_batches=BATCHES, historical_only=True, candidate_rows=candidates,
                 excluded_references=candidates - len(runs))
    for key, rows in [('maps', atlas), ('same', runs)]:
        ok = [r for r in rows if r['complete']]
        stats[key] = dict(rows=len(rows), families=len({r['family'] for r in rows}),
                          trace_hashes=len({r['trace'] for r in rows}), complete=len(ok),
                          complete_families=len({r['family'] for r in ok}),
                          failed={r['site']: r['reason'] for r in rows if not r['complete']},
                          reasons=dict(Counter(r['reason'] for r in rows)))
    return atlas, runs, stats


def save(path, rows, header):
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header.split(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(dest):
    require(not dest.exists(), 'new directory required')
    atlas, runs, stats = collect()
    dest.mkdir()
    save(dest / '地图.csv', atlas,
         'site label family grid_cm shape_sha256 map_source map_sha256 batch strict reason signed complete source trace')
    save(dest / '同条件.csv', runs,
         'site label family grid_cm model timing surface variant run strict reason signed steps tasks end_ms home_mm complete source trace')
    text = json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False)
    (dest / '统计.json').write_text(text + '\n', encoding='utf8')
    print(text)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
