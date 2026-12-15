"""Post-hoc, overlapping CW trials with frozen parameters. Never included in fitting."""
from concurrent.futures import ProcessPoolExecutor
import launch
from score_case import read, score_all
from p30_pair import OUT,require
import report

if __name__=='__main__':
    base=OUT/'v1'
    fixed=read(base/'frozen.json')
    root=base/'right_only'
    root.mkdir()
    for ix,fold in enumerate(('fit','holdout')):
        folder=root/fold
        folder.mkdir()
        for profile in fixed['evaluated']:
            require((base/fold/launch.key(profile)/'metrics.json').is_file(),'needs frozen baseline')
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(launch.job,[(ix,prof,folder,True) for prof in fixed['evaluated']]))
        score_all(folder)
    report.main(right_only=True)
