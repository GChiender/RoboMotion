"""Dispatch paired virtual missions and compare receipts with sealed results."""
import argparse,tempfile
from .source import read,sha,Path,HERE,require,put
def choose(site,items):
    jobs=[p for p in items if site=='all' or site==p[0]['site']]
    keys={(e['site'],e['case']) for e,_ in jobs}
    if not jobs or len(keys)!=len(jobs) or keys!={(k,c) for k,_ in keys for c in ['clear','range']}:
        raise ValueError('unknown or incomplete pair')
    return jobs
def main():
    from . import low_run,range_run
    p=argparse.ArgumentParser()
    p.add_argument('site',default='auto',nargs='?')
    p.add_argument('--mode',choices=['low','high'],default='low')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    runner,label=(low_run,'低障') if a.mode=='low' else (range_run,'测距')
    require(1<=a.workers<=20,'worker count')
    root=HERE/label
    site=a.site
    if site=='auto':site=max(read(root/'制动.csv'),key=lambda r:(int(r['world_ms']),float(r['peak_mm'])))['site']
    selected=choose(site,range_run.pairs())
    dest=a.out or Path(tempfile.mkdtemp(prefix='P30W-offline-'))/'任务'
    require(dest.absolute()==dest.resolve() and not dest.exists() and not dest.is_symlink(),'new folder only')
    print('仿真双工单',site,label,len(selected),dest,flush=True)
    runner.run(dest,a.workers,selected)
    for name in ['制动.csv','工况.csv']:
        require(read(dest/name)==[p for p in read(root/name) if site=='all' or site==p['site']],'mismatch '+name)
    require(sha(dest/'方案.json')==sha(root/'方案.json'),'code changed')
    put(dest/'结果.json',dict(same=True,site=site,mode=a.mode,total=len(selected),simulation_only=True))
    print('复验一致',dest,flush=True)
if __name__=='__main__':main()
