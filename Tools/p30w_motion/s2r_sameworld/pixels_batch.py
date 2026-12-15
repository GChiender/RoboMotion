"""Run at most three offline camera audits as the simulator finishes cases."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from time import monotonic, sleep
import argparse
import json
import os
from s2r_continuum.core import save
from .pixels import (JOBS, SRC, DEST, ROOT, TAPE, TIMING, inspect_case, sha, require, load)


def verify(row, seam):
    base = SRC / row['arm'] / row['site']
    p = ROOT / row['source']
    raw, = base.rglob('camera.npz')
    rgb, = base.rglob(row['site']+'-rgb.npz')
    files = ((p, 'trace'), (p.with_name('review.json'), 'review'), (p.with_name('rounds.json'),'rounds'),
             (raw.with_name('设计.json'),'design'), (raw,'clock'), (rgb,'rgb'), (p.parent.parent/'async.npz','bus'))
    require(p.is_relative_to(base) and sha(p.with_name('boundary.npz')) == seam['boundary_sha']
            and all(sha(file) == row[name+'_sha'] for file,name in files), 'changed evidence')


def run(job, cache):
    arm, site = job
    path = cache / f'{arm}_{site}.json'
    if path.exists():
        row, seam = load(path)
        require(all((item['arm'],item['site']) == job for item in (row,seam)), 'case collision')
        verify(row, seam)
        return row, seam
    row, seam = inspect_case(*job)
    verify(row, seam)
    with path.open('x',encoding='utf-8') as f:
        json.dump([row,seam],f,allow_nan=False,indent=2,ensure_ascii=False)
    return row, seam


def batch(seconds, workers, jobs, cache):
    deadline = monotonic()+seconds
    done, busy = {}, {}
    pending = jobs.copy()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or busy:
            for job in pending.copy():
                if len(busy) >= workers:
                    break
                rc = SRC/'日志'/('%s_%s.log.rc'%job)
                if rc.is_file() and rc.stat().st_size:
                    require(rc.read_text().strip() == '0', f'simulation failed {job}')
                    pending.remove(job)
                    busy[pool.submit(run, job, cache)] = job
                    print('start', *job, flush=True)
            if busy:
                for future in wait(busy,timeout=4,return_when=FIRST_COMPLETED).done:
                    job = busy.pop(future)
                    done[job] = future.result()
                    row, seam = done[job]
                    print('done', len(done), *job, row['pixels'], row['reason'], seam['release_ms'], flush=True)
            elif pending:
                if monotonic() >= deadline:
                    raise TimeoutError(f'missing {pending}')
                sleep(4)
    return [done[j] for j in jobs]


def publish(results, code):
    rows, seams = zip(*results,strict=True)
    require(len(rows)==len(JOBS) and len({r['source'] for r in rows})==len(JOBS) and
            all([(r['arm'],r['site']) for r in table] == JOBS for table in (rows,seams)), 'batch coverage')
    def total(key):
        return sum(r[key] for r in rows)
    stats = dict(cases=len(rows), pairs=total('pairs'), delivered=total('delivered'), pending=total('pending'),
                 pixels=total('pixels'), classified=total('raw_classified'), trajectory_ticks=total('trajectory_ticks'),
                 update_ticks=total('update_ticks'), tape_exhausted=total('tape_exhausted'),
                 handoffs=sum(s['cut_ms'] is not None for s in seams),
                 released=sum(s['release_ms'] is not None for s in seams),
                 boundary_rows=sum(s['boundary_count'] for s in seams),
                 tape_sha=TAPE, measured_sha=TIMING, audit_sha=code, offline=True, gpu=False)
    require(stats['pixels']==stats['classified']==2*stats['pairs'] and
            stats['delivered']+stats['pending']==stats['pairs'], 'aggregate consistency')
    output = DEST/'正式'
    output.mkdir()
    save(output/'逐场.csv',rows)
    save(output/'逐单交接.csv',seams)
    with (output/'汇总.json').open('x',encoding='utf-8') as f:
        json.dump(stats,f,allow_nan=False,indent=2,ensure_ascii=False)
    print(stats,flush=True)


def versions():
    return {name:sha(Path(__file__).with_name(name+'.py')) for name in ('pixels','pixels_batch')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wait',type=int,default=0,help='seconds to wait for simulator logs')
    ap.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    ap.add_argument('--case',choices=['/'.join(j) for j in JOBS],help='check one case, no publication')
    args = ap.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1'
            and not os.sched_getaffinity(0)-set([*range(8),*range(16,24),*range(28,32)]),'CPU mode')
    jobs = [tuple(args.case.split('/'))] if args.case else JOBS
    code = versions()
    cache = DEST / '校验' / '-'.join(h[:14] for h in code.values())
    cache.mkdir(parents=True,exist_ok=True)
    results = batch(args.wait,args.workers,jobs,cache)
    require(versions() == code, 'changed implementation')
    if args.case:
        print(results[0])
    else:
        publish(results,code)
