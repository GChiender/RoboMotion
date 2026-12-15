"""Replay a frozen job in a new physical world. Only local simulation is connected."""
import argparse,sys,tempfile,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .source import load,HERE,read,MODES,require,put,sha
from .settle import execute
from .lock import freeze

def select(site,mode,maps,rows):
    require(mode in MODES or mode=='all','unknown condition')
    if site=='auto':
        require(mode=='detour','automatic prioritization is for detour only')
        good=[r for r in rows if r['arm']=='wait' and r['mode']==mode and r['outcome']=='complete'
              and r['strict']=='1' and r['site'] in maps and float(r['lower_m'])>0]
        require(good,'no eligible job')
        site=min(good,key=lambda r:float(r['lower_m']))['site']
    require(site=='all' or site in maps,'unknown site')
    return [(s,m) for s in maps for m in MODES if site in (s,'all') and mode in (m,'all')]

def main():
    parser=argparse.ArgumentParser(description='P30W 离线 Agent 调度，无真机接口')
    parser.add_argument('site',nargs='?',default='auto')
    parser.add_argument('--mode',choices=(*MODES,'all'),default='detour')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    require(1<=args.workers<=24,'workers 1-24')
    maps=load()
    rows=read(HERE/'评估/工单.csv')
    jobs=select(args.site,args.mode,maps,rows)
    require(freeze()==json.loads((HERE/'冻结.json').read_text()) and
            sha(Path(__file__).with_name('settle.py'))==json.loads((HERE/'延长/设计.json').read_text())['code'],'locked code')
    dest=args.out or Path(tempfile.mkdtemp(prefix='P30W-inspect-'))/'simulation'
    require(not dest.exists() and not dest.is_symlink() and dest.absolute()==dest.resolve(),'new local output required')
    dest.mkdir(mode=0o700)
    (dest/'policy').mkdir()
    put(dest/'schedule.json',dict(jobs=jobs,online=False,hardware=False,selection=args.site))
    recorded={(r['site'],r['mode']):r for r in rows if r['arm']=='wait'}
    print('仅离线仿真',len(jobs),'单',dest,flush=True)
    reports=[]
    with ProcessPoolExecutor(min(args.workers,len(jobs))) as pool:
        for a,s,m,outcome,ms in pool.map(execute,[(dest,'policy',s,m,maps[s],True) for s,m in jobs]):
            row=recorded[s,m]
            folder=dest/a/(s+'_'+m)
            d=json.loads((folder/'log.json').read_text())
            same=sha(folder/'trace.npz')==row['digest'] and sha(folder/'log.json')==row['ledger']
            points=[v['station'] for v in d['visits']]
            reports.append(dict(site=s,mode=m,outcome=outcome,exact=same,ms=ms,visited=points,
                    unvisited=sorted({1,2,3}-set(points)),home=outcome in ('returned','complete')))
            print(s,m,outcome,ms,'ms','实到站点',points,'复验一致',same,flush=True)
    put(dest/'results.json',reports)
    require(all(r['exact'] for r in reports),'simulation mismatch')
if __name__=='__main__':main()
