"""Offline dispatch of frozen missions. No device endpoints."""
from .source import HERE,read,put,require,Path
import argparse,tempfile
from . import red_patrol as rp,red_report as audit
SRC=HERE.parent/'redundant'
def select(site,case):
    if site=='auto':
        risk=(e for e in read(SRC/'正式/制动.csv') if e['case']=='single_low')
        site=max(risk,key=lambda r:(int(r['world_ms']),float(r['peak_mm'])))['site']
    return site,len(rp.inputs(site,case))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('site',default='auto',nargs='?')
    parser.add_argument('--case',default='all',choices=rp.CASES+('all',))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    site,n=select(a.site,a.case)
    require(0<a.workers<=16,'workers')
    dest=a.out or Path(tempfile.mkdtemp(prefix='P30W-patrol-'))/'任务'
    require(dest.is_absolute() and dest.resolve()==dest and not dest.is_symlink() and not dest.exists(),'new local directory only')
    print('仿真派单',site,a.case,n,dest,flush=True)
    rp.run(dest,a.workers,site,a.case)
    audit.run(dest,a.workers)
    for f in ['工单.csv','制动.csv']:
        expected=[r for r in read(SRC/'正式'/f) if site in (r['site'],'all') and a.case in (r['case'],'all')]
        path=dest/'正式'/f
        rows=read(path) if path.is_file() else []
        require(rows==expected,'unexpected '+f)
    jobs=read(dest/'正式/工单.csv')
    require(len(jobs)==n,'incomplete')
    put(dest/'派单结果.json',dict(same=True,count=n,site=site,simulation_only=True,records=jobs))
    print('已复现',n,'完巡',sum(e['outcome']=='complete' for e in jobs))
if __name__=='__main__':main()
