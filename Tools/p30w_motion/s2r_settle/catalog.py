"""Offline searchable evidence from all five sealed trees. Never connect to the robot."""
import sqlite3
import sys
from pathlib import Path
from contextlib import closing
from s2r_clock.catalog import relative, require, sha, table, put

MOTION = Path('原厂策略闭环/反馈相位01')
TREES = [MOTION, MOTION.with_name('初始接触01'), Path('视觉/失联长停01'),
         Path('视觉/实录通行01'), Path('视觉/调度净空01')]
PREFIX = ['motion', 'onset', 'park', 'rgb', 'gate']
KEYS = {'复验搜索':'review_grid', '复验选定':'review_best', '开发搜索':'dev_grid',
        '开发选定':'dev_best', '短期预测/轨迹':'short_traces', '短期预测/支持':'support',
        '短期预测/分段':'forecast', '短期预测/分轴':'axis', '短期预测/逐窗':'windows',
        '自由积分/轨迹':'loop_traces', '自由积分/误差':'loop', '自由积分/逐轴':'loop_axis',
        '滚动对照/轨迹':'roll_traces', '滚动对照/误差':'roll', '滚动对照/逐轴':'roll_axis',
        '分组':'groups', '初态':'state', '逐边沿':'edges', '配对':'pairs',
        '再动':'motion', '逐次':'cases'}


def check(root):
    sums = root/'SHA256SUMS'
    require(not root.is_symlink() and not sums.is_symlink() and sums.is_file(), 'missing checksum')
    found = set()
    for p in root.rglob('*'):
        require(not p.is_symlink() and p.resolve().is_relative_to(root.resolve()), 'alias')
        if p.is_file() and p != sums:
            found.add(p)
    expected = {}
    for line in sums.read_text().splitlines():
        digest, filename = line.split('  ', 1)
        f = root/relative(filename)
        require(f in found and f not in expected and sha(f) == digest, 'bad checksum '+filename)
        expected[f] = digest
    require(expected and found == set(expected), 'unindexed files')
    return expected


def run(root, db):
    require(not db.exists() and not db.is_symlink(), 'new output required')
    sources, artifacts, fields = [], [], []
    with closing(sqlite3.connect(db)) as cx, cx:
        for t, prefix in zip(TREES, PREFIX, strict=True):
            group = root/t
            result = check(group)
            sums = group/'SHA256SUMS'
            result[sums] = sha(sums)
            for f, digest in sorted(result.items()):
                rel = f.relative_to(root).as_posix()
                artifacts.append(dict(folder=prefix, path=rel, sha256=digest, size=f.stat().st_size))
                if f.suffix != '.csv':
                    continue
                tag = f.relative_to(group).with_suffix('').as_posix()
                name = prefix+'_'+KEYS.get(tag, tag)
                n, mapping = table(cx, f, name)
                sources.append(dict(table_name=name, path=rel, sha256=digest, rows=n))
                fields.extend(dict(table_name=name, column_name=k, original=v) for k,v in mapping.items())
        for name, rows in [('artifacts',artifacts), ('sources',sources), ('fields',fields)]:
            put(cx, name, rows)
        cx.execute('create unique index paths on artifacts(path)')
        cx.execute('create unique index scores on motion_axis(source,mode,horizon_ms,axis)')
        cx.execute('create unique index steps on gate_walk(site,mode,"index")')
        cx.execute('create unique index faults on park_cases(id,model,mode,brake)')
        require(cx.execute('select count(*) from motion_axis').fetchone()==(4560,), 'forecast coverage')
        require(cx.execute('select sum(lost),sum(extension_lost),sum(permits),sum(final_still) from park_cases').fetchone()==(22,8,0,480), 'hold')
        require(cx.execute('select count(*),count(distinct site) from gate_walk').fetchone()==(2696,60),'map coverage')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',), 'integrity')
    print(dict(tables=len(sources)+3, files=len(artifacts), csv_rows=sum(r['rows'] for r in sources),
               sqlite_sha256=sha(db)))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
