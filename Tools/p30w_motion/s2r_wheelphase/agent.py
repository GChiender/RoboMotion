"""Select one or more frozen local missions. A stop can never cause a hardware command."""
import argparse,tempfile
from .audit import check_row
from .patrol import run,tasks,CASES
from .source import HERE,require,read,put,Path
import json
def select(site,case):
    if site=='auto':
        site=max(read(HERE/'复核/工单.csv'),key=lambda r:float(r['peak_mm']))['site']
    items=[item for item in tasks() if (site=='all' or item[0]['site']==site) and (case=='all' or item[0]['case']==case)]
    require(len(items)>0,'unknown job')
    return items
def main():
    p=argparse.ArgumentParser()
    p.add_argument('site',nargs='?',default='auto')
    p.add_argument('--case',choices=CASES+('all',),default='all')
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    require(1<=a.workers<=20,'workers')
    dest=a.out or Path(tempfile.mkdtemp(prefix='P30W-stops-'))/'任务'
    require(dest.absolute()==dest.resolve() and not dest.exists() and not dest.is_symlink(),'new folder only')
    rows=select(a.site,a.case)
    print('离线派单',dest,len(rows),rows[0][0]['site'],flush=True)
    run(dest,a.workers,rows)
    ref={(r['site'],r['case']):r for r in read(HERE/'复核/工单.csv')}
    results=[]
    for pair in rows:
        r,_=check_row((dest,pair))
        same=all(str(v)==ref[r['site'],r['case']][k] for k,v in r.items() if v is not None)
        results.append(dict(site=r['site'],case=r['case'],same=same,peak_mm=r['peak_mm'],confirm_ms=r['confirm_ms'],contact=r['contact']))
    put(dest/'派单结果.json',results)
    print(json.dumps(results,ensure_ascii=False))
    require(all(r['same'] for r in results),'divergence')
if __name__=='__main__':main()
