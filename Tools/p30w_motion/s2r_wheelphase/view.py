"""Self-contained interactive browser report built solely from the local layer."""
import json,sys
from .source import *
def render(root):
    rows=read(root/'复核/工单.csv')
    data={r['site']+r['case']:dict(r,s=[]) for r in rows}
    for r in read(root/'复核/运动.csv'):
        if 0<=int(r['ms'])<=1800:data[r['site']+r['case']]['s'].append([round(float(r[k]),6) for k in ['ms','cmd','speed','mm','spin']])
    groups=[r for r in read(root/'对照/分组.csv') if r['kind']=='long' and r['skip']=='0' and r['arm'] in ('gap120','four','smooth','pair120','zero')]
    payload=json.dumps(dict(runs=data,groups=groups),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    return Path(__file__).with_name('viewer.html').read_text().replace('DATA_HERE',payload)
if __name__=='__main__':
    f=Path(sys.argv[1])/'支撑与停车.html'
    text=render(f.parent)
    if not f.exists():
        with f.open('x') as fd:fd.write(text)
    require(f.read_text()==text,'changed')
    print(f)
