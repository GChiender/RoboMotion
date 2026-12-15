"""Repeat one frozen offline mission. No command interface or network transport."""
import argparse, csv, tempfile
from pathlib import Path
from . import catalog, edge, recheck, simulate, validate
from .store import ROOT, safe_copy, sha, require
from s2r_settle.catalog import relative

SITES = tuple('K'+str(i) for i in range(201,213))


def request(site):
    if site not in SITES:
        raise ValueError('请选择 K201 到 K212')
    return site


def classify(row):
    clean = row['strict']==1 and row['occupied_permits']==0
    if row['no_occupied_permit'] != int(clean):
        raise ValueError('任务与许可汇总不符')
    return 0 if clean else 3


def original(source, site, part, sums):
    rel = Path(part+'核对/任务.csv')
    require(sha(source/rel)==sums[rel], 'reference')
    with (source/rel).open(encoding='utf-8-sig',newline='') as stream:
        row, = (r for r in csv.DictReader(stream) if r['site']==site and r['mode']=='alert')
    return row


def run(site):
    site = request(site)
    source = simulate.O / ROOT
    manifest = source/'SHA256SUMS'
    require(sha(manifest)==catalog.MANIFEST,'manifest')
    sums = {relative(s[66:]):s[:64] for s in manifest.read_text().splitlines()}
    prior = original(source,site,'相位',sums)
    expected = original(source,site,'净空',sums)
    trace = relative(prior['source'])
    maps,model,meta = edge.config()
    out = Path(tempfile.mkdtemp(prefix='p30w-crossing-'))
    print('离线仿真',site,maps[site]['label'],expected['provider'],out,flush=True)
    for rel in (trace,trace.with_name('review.json'),trace.parents[1]/'result.json'):
        require(sha(source/rel)==sums[rel], 'old result')
        safe_copy(source/rel,out/rel)
    root = out/'净空'
    simulate.tx.prepare(root/'alert',maps)
    recheck.job((root,model,meta['margin'],site,'alert'))
    data = validate.audit((root,model,dict(maps=maps,model=meta),site,'alert'))
    for key,rows in zip(('任务','回执','点检','横穿'),data,strict=True):
        validate.csv_out(out/(key+'.csv'),rows)
    with (out/'任务.csv').open(encoding='utf-8-sig',newline='') as stream:
        actual, = csv.DictReader(stream)
    require(actual==expected, 'offline replay mismatch')
    row, = data[0]
    code = classify(row)
    simulate.write(out/'验收.json',dict(site=site,synthetic=True,offline=True,
                   reference=catalog.MANIFEST,matched=True,exit_status=code,metrics=row))
    print('与封存轨迹一致。签收',row['signed'],'处，撤销相对进入',row['delay_ms'],
          'ms，占道许可重叠',20*row['occupied_permits'],'ms。', '待复核' if code else '仿真通过')
    return code


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='仅重跑已封存的离线横穿场景')
    parser.add_argument('site',choices=SITES)
    raise SystemExit(run(parser.parse_args().site))
