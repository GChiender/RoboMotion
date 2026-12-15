"""Run the unchanged frozen main, flat, clean jointloop trials for P65..P76."""
import sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .sites import md,layouts,validate


def matrix(folder):
    return [(folder,r,'flat',m,'clean',900000) for m in ('sr9','fit1') for r in layouts()]


def table(path,rows):
    with path.open('x',encoding='utf-8-sig') as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def offline():
    def deny(evt,args):
        if evt in ('socket.connect','socket.sendto','socket.getaddrinfo'):raise RuntimeError('offline')
    sys.addaudithook(deny)


def run(root):
    rooms=layouts()
    rows=validate(rooms)
    root.mkdir()
    md.write(root/'地图.json',{r['id']:dict(label=r['name'],**r) for r in rooms})
    table(root/'规划.csv',rows)
    folder=root/'main'
    folder.mkdir()
    jobs=matrix(folder)
    files=[Path(md.__file__).with_name(k+'.py') for k in ['mission','sight','bus','fusion','land','land_camera','audit']]
    files+=[Path(__file__),Path(__file__).with_name('sites.py')]
    md.write(folder/'design.json',dict(tasks=[(s['id'],*a) for _,s,*a in jobs],
            code={p.name:md.sha(p) for p in files},maps=md.sha(root/'地图.json')))
    with ProcessPoolExecutor(max_workers=6) as pool:
        res=list(pool.map(md.trial,jobs))
    md.write(folder/'results.json',res)


if __name__=='__main__':
    offline()
    run(Path(sys.argv[1]))
