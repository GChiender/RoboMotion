"""Lock source, rebuild and compare real and synthetic timing tables."""
import csv, sys, json
from pathlib import Path
from tempfile import TemporaryDirectory
from . import pair, pair_history as h, pair_sweep as sweep, pair_gate as guard
from s2r_transfer import sessions

BASE=h.ROOT/'unit_tests/task_p30w_s2r_rebound/pair'

def freeze():
    files=[Path(mod.__file__) for mod in (h,sweep,guard,pair,sessions)]
    files.extend([Path(__file__),BASE/'plan.md',h.SOURCE/'SHA256SUMS'])
    return {str(f.relative_to(h.ROOT)):h.sha(f) for f in files}

def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def simulate(folder):
    locked=json.loads((BASE/'冻结.json').read_text())
    h.require(freeze()==locked,'source changed')
    hist=list(h.measure())
    physical=list(h.summarize(hist))
    cases,traces=sweep.collect()
    summary=list(sweep.summarize(cases))
    h.require(len(hist)==884 and len(cases)==3375 and len(traces)==18000,'coverage')
    h.require(freeze()==locked,'concurrent change')
    for name,rows in [('实录窗',hist),('实录统计',physical),('模拟时序',cases),('时序统计',summary),('模拟节拍',traces)]:
        table(folder/(name+'.csv'),rows)
        print(name,len(rows))
    with (folder/'冻结.json').open('x') as f: json.dump(locked,f,ensure_ascii=False,indent=2)

if __name__=='__main__':
    mode,=sys.argv[1:]
    if mode=='freeze':
        with (BASE/'冻结.json').open('x') as f:json.dump(freeze(),f,ensure_ascii=False,indent=2)
    elif mode in ('run','verify'):
        out=BASE/'正式'
        with TemporaryDirectory(dir=BASE) as temp:
            folder=Path(temp)/'数据'
            folder.mkdir()
            simulate(folder)
            if mode=='run':
                h.require(not out.exists() and not out.is_symlink(),'destination exists')
                folder.rename(out)
            else:
                for f in folder.iterdir():
                    h.require(h.sha(f)==h.sha(out/f.name),'mismatch '+f.name)
                print('verified',len(list(folder.iterdir())))
    else:raise ValueError('mode')
