"""Optionally audit the tail of a large ready queue on otherwise idle CPUs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from .pixels import JOBS, SRC, DEST, require
from .pixels_batch import run, versions


def choose(ready, claimed, slots):
    # Leave the next three complete waves to the main three readers.
    tail = [j for j in ready if j not in claimed][9:]
    return tail[::-1][:slots]


def snapshot(cache):
    ready, claimed = [], set()
    for j in JOBS:
        rc = SRC/'日志'/('%s_%s.log.rc'%j)
        if rc.exists() and rc.read_text().strip() == '0':
            ready.append(j)
        if (cache/('%s_%s.json'%j)).exists():
            claimed.add(j)
    for line in (DEST/'滚动.log').read_text().splitlines():
        if line.startswith('start '):
            claimed.add(tuple(line.split()[1:3]))
    return ready, claimed


def main():
    cpus = os.sched_getaffinity(0)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1'
            and cpus <= set([*range(8,16),*range(24,28)]), 'spare CPUs only')
    slots = int(sys.argv[1])
    require(1 <= slots <= min(len(cpus),6), 'spare slots')
    code = versions()
    cache = DEST/'校验'/'-'.join(h[:14] for h in code.values())
    jobs = choose(*snapshot(cache),slots)
    if not jobs:
        print('No backlog.')
        return
    print('isolated verification', jobs, flush=True)
    with TemporaryDirectory(dir=DEST) as stage, ProcessPoolExecutor(max_workers=slots) as pool:
        reads = {pool.submit(run,j,Path(stage)):j for j in jobs}
        for future in as_completed(reads):
            job = reads[future]
            row, _ = future.result()
            require(versions()==code, 'audit changed')
            ready, claimed = snapshot(cache)
            todo = [j for j in ready if j not in claimed]
            # Never offer a cache hit for an active job, nor for either of the next two waves.
            if job not in todo[6:]:
                print('main queue has priority', job, flush=True)
                continue
            name = '%s_%s.json'%job
            os.link(Path(stage)/name, cache/name)
            print('verified', job, row['pixels'], flush=True)


if __name__ == '__main__':
    main()
