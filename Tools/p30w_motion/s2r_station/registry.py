"""Portable read-only rendering from the verified catalog."""
from contextlib import closing
from pathlib import Path
import sqlite3,json
from .rooms import HERE,load,sha,require

def rows():
    db=HERE/'巡检.sqlite3'
    require(sha(db)==load(HERE/'回读.json')['sqlite_sha256'],'unexpected index')
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as cx:
        return cx.execute("""SELECT w.site,w.label,w.family,w.grid_cm,w.shape_sha256,t.provider
            FROM station_worlds w LEFT JOIN station_tours t USING(site)
            ORDER BY t.provider IS NULL,w.site""").fetchall()

def render(items):
    packed=json.dumps(items,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    return Path(__file__).with_name('registry.html').read_text().replace('@@DATA@@',packed)

if __name__=='__main__':
    out=HERE/'环境目录.html'
    content=render(rows())
    if not out.exists():
        with out.open('x') as f:f.write(content)
    require(out.read_text()==content,'different registry')
    print('MATCH registry',sha(out))
