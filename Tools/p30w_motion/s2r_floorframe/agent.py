"""Select one or more frozen local missions. A stop can never cause a hardware command."""
import argparse,tempfile
from .patrol import run,tasks,CASES
from .source import HERE,require,read,put,Path
import json
def select(site,case):
    if site=='auto':
        site=max(read(HERE/'巡检/制动.csv'),key=lambda r:(int(r['world_ms']),float(r['peak_mm'])))['site']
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
    wanted={(e['site'],e['case']) for e,row in rows}
    for file in ('工单.csv','制动.csv','扫描.csv'):
        ref=[r for r in read(HERE/'巡检'/file) if (r['site'],r['case']) in wanted]
        got=read(dest/file) if (dest/file).exists() else []
        require(ref==got,'different '+file)
    results=read(dest/'工单.csv')
    put(dest/'派单结果.json',dict(same=True,simulation_only=True,count=len(rows),records=results))
    print(json.dumps({(r['site']+' '+r['case']):r['reason'] for r in results},ensure_ascii=False))
if __name__=='__main__':main()
