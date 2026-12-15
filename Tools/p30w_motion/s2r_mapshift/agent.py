"""Offline LangGraph jobs on the pinned map panel. No real-world adapter."""
import tempfile,argparse
from pathlib import Path
from .source import load,read,put,sha,require,CASES,HERE
from . import freeze,panel
def select(site,mode,maps,brakes):
    require(mode in ('all','pair',*CASES),'invalid case')
    if site=='auto':
        require(mode=='pair','自动复核只适用定位对照')
        valid=[x for x in brakes if x['mode']=='drift' and x['site'] in maps and 0<=float(x['stop_mm'])<float('inf')]
        require(valid,'empty source')
        site=max(valid,key=lambda x:float(x['stop_mm']))['site']
    require(site=='all' or site in maps,'场地不存在')
    cases=CASES if mode=='all' else ('drift','blind') if mode=='pair' else (mode,)
    return [(s,m) for s in maps if site in ('all',s) for m in cases]
def main():
    p=argparse.ArgumentParser(description='动态复核，仅仿真')
    p.add_argument('site',nargs='?',default='auto')
    p.add_argument('--mode',choices=('pair','all',*CASES),default='pair')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    freeze.check()
    maps=load()
    jobs=select(args.site,args.mode,maps,read(HERE/'评估/制动.csv'))
    dest=args.out or Path(tempfile.mkdtemp(prefix='P30W-map-'))/'仿真'
    require(dest.absolute()==dest.resolve() and not dest.exists() and not dest.is_symlink(),'new directory only')
    require(1<=args.workers<=24,'worker count')
    dest.mkdir(mode=0o700)
    put(dest/'派单.json',dict(offline=True,hardware=False,selected=jobs))
    print('P30W 本地仿真',len(jobs),'单',dest,flush=True)
    panel.batch(dest/'原始',{s:maps[s] for s,m in jobs},list(dict.fromkeys(m for s,m in jobs)),args.workers)
    ref={(x['site'],x['mode']):x for x in read(HERE/'评估/工单.csv')}
    import json
    rows=[]
    for k in jobs:
        s,m=k
        directory=dest/'原始'/(s+'_'+m)
        ledger=json.loads((directory/'log.json').read_text())
        same=all(sha(directory/name)==ref[k][field] for name,field in [('log.json','events'),('trace.npz','trace')])
        rows.append(dict(site=s,mode=m,status=ledger['outcome'],same=same,
                visits=ledger['stations'],missing=sorted({1,2,3}-set(ledger['stations'])),
                stop=ledger['stop'],time_ms=ledger['ms']))
    put(dest/'结果.json',rows)
    require(all(x['same'] for x in rows),'simulation mismatch')
    print('与封存轨迹和事件一致',len(rows))
if __name__=='__main__':main()
