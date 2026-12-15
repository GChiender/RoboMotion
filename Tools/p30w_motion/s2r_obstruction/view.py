"""Build a portable local comparison page from the sealed data alone."""
import json,sys
from pathlib import Path
from .source import read,HERE
def render(src):
    e=src/'评估'
    matrix=json.loads((e/'地图.json').read_text())
    def identity(r):return r['site']+'-'+r['mode']+'-'+r['arm']
    runs={identity(r):dict(r,track=[],receipts=[]) for r in read(e/'工单.csv')}
    for x in read(e/'轨迹.csv'):
        runs[identity(x)]['track'].append([int(x['ms']),float(x['x']),float(x['y']),float(x['heading'])])
    for x in read(e/'回执.csv'):
        runs[identity(x)]['receipts'].append([int(x['end_ms']),x['skill'],x['station'],float(x['mm']),float(x['error_deg']),int(x['success'])])
    blob=json.dumps([matrix,runs],separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    return Path(__file__).with_name('viewer.html').read_text().replace('__INPUT__',blob)

if __name__=='__main__':
    page=HERE/'受阻巡检.html'
    contents=render(Path(sys.argv[1]))
    if page.exists():assert page.read_text()==contents
    else:
        with page.open('x') as f:f.write(contents)
    print(page)
