"""Bind the receipt experiments and physical stop trials by map. All inputs stay local."""
import csv
import json
import sqlite3
import sys
from pathlib import Path
from contextlib import closing
from .catalog import require


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def bundle(layout, db, receipt):
    maps = json.loads(layout.read_text())
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)) as cx:
        for site, m in maps.items():
            h, n = cx.execute('select geometry,steps from gate_routes where site=?',(site,)).fetchone()
            require(h==m['hash'], 'map mismatch')
            data = cx.execute('''select model,mode,brake,shift_mm,heading_deg,lost,extension_lost,
                                permits,final_still from park_cases where id=? order by 1,2,3''',(site,)).fetchall()
            require(len(data)==8 and all(row[7:]==(0,1) for row in data), 'physical coverage')
            m.update(park=data,steps=n,hybrid=[],gpt=[])
    for a in rows(receipt/'actions.csv'):
        if a['pattern']!='paused':
            continue
        steps = maps[a['site']][a['mode']]
        require(len(steps)==int(a['index']), 'step order')
        steps.append([a['skill'],float(a['x']),float(a['y']),[]])
    for e in rows(receipt/'events.csv'):
        if e['pattern']!='paused':
            continue
        accept = e['stage']=='confirmed'
        require(e['pending']=='0' and int(e['forwarded'])==int(accept) and
                int(e['cursor'])==int(e['index'])+accept,'advance')
        steps = maps[e['site']][e['mode']]
        steps[int(e['index'])][3].append([int(e['ms']),e['stage'],e['status']])
    for m in maps.values():
        for k in ('hybrid','gpt'):
            require(len(m[k])==m['steps'] and all(len(x[3])==6 and x[3][-1][1]=='confirmed'
                    for x in m[k]), 'receipt coverage')
    require(len(maps)==60 and len({m['hash'] for m in maps.values()})==60 and
            sum(m['steps'] for m in maps.values())==1348,'map coverage')
    return maps


def main(layout, db, receipt, out):
    payload = json.dumps(bundle(layout,db.resolve(),receipt),ensure_ascii=False,separators=(',',':'))
    template = Path(__file__).with_name('browse.html').read_text()
    with out.open('x') as f:
        f.write(template.replace('/*DATA*/',payload.replace('<',r'\u003c')))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
