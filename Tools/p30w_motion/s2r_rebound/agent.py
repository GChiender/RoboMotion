"""Local simulation job selection. No cloud or physical adapters are loaded."""
import argparse,tempfile
from .patrol import *
from .checkpoint import read
def pick(site,arm):
    entries=panel()
    if site=='auto':
        choices=read(HERE/'评估/工单.csv')
        site=max(choices,key=lambda x:(int(x['lookback_ms']),float(x['length'])))['site']
    selected=[r for r in entries if (site=='all' or site==r[0]) and (arm=='all' or arm==r[1])]
    if not selected:raise ValueError('unknown site or test')
    return selected
def main():
    p=argparse.ArgumentParser()
    p.add_argument('site',nargs='?',default='auto')
    p.add_argument('--arm',choices=['light','plus','minus','lost','all'],default='all')
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    require(1<=a.workers<=24,'workers')
    dest=a.out or Path(tempfile.mkdtemp(prefix='P30W-rebound-'))/'任务'
    require(dest.absolute()==dest.resolve() and not dest.exists() and not dest.is_symlink(),'new folder only')
    rows=pick(a.site,a.arm)
    print('离线派单',dest,len(rows),rows[0][0],flush=True)
    run(dest,rows,a.workers)
    ref={(r['site'],r['arm']):r for r in read(HERE/'评估/工单.csv')}
    results=[]
    for site,arm,mode,bias,_ in rows:
        folder=dest/arm/(site+'_'+mode)
        same=all(sha(folder/k)==ref[site,arm][n] for k,n in [('log.json','events'),('trace.npz','trace'),('sign.npz','sign_sha')])
        d=json.loads((folder/'log.json').read_text())
        results.append(dict(site=site,arm=arm,bias=bias,outcome=d['outcome'],stations=d['stations'],same=same,
            missing=sorted({1,2,3}-set(d['stations'])),stop=d['stop']))
    put(dest/'派单结果.json',results)
    require(all(r['same'] for r in results),'replay diverged')
if __name__=='__main__':main()
