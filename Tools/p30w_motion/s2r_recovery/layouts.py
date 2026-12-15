"""Check footprint diversity independently of labels, starts, headings and checkpoints."""
import csv, hashlib, json, sqlite3, sys
from pathlib import Path
from contextlib import closing


def footprint(s):
    width,height = (round(v*100) for v in s['size'])
    cells = bytearray(width*height)
    for x0,y0,x1,y1,_ in s['boxes']:
        a,b,c,d = (round(x*100) for x in (x0,y0,x1,y1))
        if not 0<=a<c<=width or not 0<=b<d<=height:
            raise ValueError(str((a,b,c,d,width,height)))
        for j in range(b,d):
            cells[width*j+a:width*j+c] = bytes([1])*(c-a)
    return hashlib.sha256(f'{width}x{height}/'.encode()+cells).hexdigest()


def export(source, db, dest):
    old = json.loads((source/'提前修正/simA/sync100/late/45/normal/normal/bounded/地图.json').read_text())
    new = json.loads((source/'双地面/设计.json').read_text())['sites']
    if set(old).intersection(new):
        raise ValueError('overlap')
    maps = {**old, **new}
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as cx:
        old_runs = dict(cx.execute('SELECT site,count(*) FROM arrival_runs GROUP BY site'))
        runs = dict(cx.execute('SELECT site,count(*) FROM crossing_runs GROUP BY site'))
    if set(maps)!=set(old_runs) or not set(runs)<=set(maps):
        raise ValueError('missing labels')
    rows = [dict(site=k,family=s['family'],name=s['label'],challenge=s['challenge'],width_m=s['size'][0],
                 height_m=s['size'][1],obstacles=len(s['boxes']),checkpoints=len(s['points']),
                 prior_records=old_runs[k],crossing_runs=runs.get(k,0),geometry_cm=footprint(s),original=s['hash'])
            for k,s in sorted(maps.items())]
    print('layouts',len(rows),'families',len({r['family'] for r in rows}),'footprints',len({r['geometry_cm'] for r in rows}))
    if not len({r['geometry_cm'] for r in rows})==len(maps)==168:
        raise ValueError('repeated geometry')
    with dest.open('x',encoding='utf-8-sig',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    export(*map(Path,sys.argv[1:]))
