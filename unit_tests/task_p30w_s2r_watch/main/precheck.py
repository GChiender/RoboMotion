from s2r_watch.catalog import *
from s2r_watch.missions import HERE
from s2r_blind.runs import HERE as OLD
from tempfile import TemporaryDirectory
with TemporaryDirectory() as d:
    path=Path(d)
    root=path/ROOT
    for label in ('核验','对时','time','pack','fit',''):
        base=HERE/label if label in ('核验','对时','') else HERE.parent/label/'正式'
        for f in base.glob('*.csv'):
            if f.stem in ('路线判定','调度复核') or label:
                safe_copy(f,root/label/f.name)
    import csv
    for label in ('核验','对时'):
        for r in csv.DictReader((root/label/'任务.csv').open(encoding='utf-8-sig')):
            if r['branch']!='prior':
                safe_copy(HERE/r['source'],root/r['source'])
    with (root/'SHA256SUMS').open('x') as out:
        for f in sorted(root.rglob('*')):
            if f.is_file() and f.name!='SHA256SUMS':print(sha(f),f.relative_to(root),sep='  ',file=out)
    print(build(path,OLD/'巡检.sqlite3',path,sha(root/'SHA256SUMS')))
