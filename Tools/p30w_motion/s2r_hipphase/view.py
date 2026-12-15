"""Self-contained report. Source data are restricted to the restorable layer."""
import json,sys
from .source import *
def render(root):
    m=root/'评估';g=root/'分析'
    extra=root/'新场评估'
    jobs=read(extra/'工单.csv')+read(m/'工单.csv')
    by={(r['site'],r['arm']):r for r in jobs}
    for row in jobs:
        row.update(path=[],reviews=[])
    for r in read(m/'轨迹.csv')+read(extra/'轨迹.csv'):
        by[r['site'],r['arm']]['path'].append([int(r['ms']),float(r['x']),float(r['y']),int(r['version'])])
    for r in read(m/'读牌.csv')+read(extra/'读牌.csv'):
        by[r['site'],r['arm']]['reviews'].append([r['ms'],r['decision'],r['reason']])
    maps=json.loads((m/'地图.json').read_text())
    maps.update(json.loads((extra/'地图.json').read_text()))
    geometry={s:dict(**v['shape'],late=v['plans']['detour']['extra'],reopen=v['plans']['blocked']['extra']) for s,v in maps.items()}
    waves={}
    for r in read(g/'轨迹.csv'):
        waves.setdefault(r['clip'],{}).setdefault(r['arm'],[]).append(
            [round(float(r[k]),6) for k in ['ms','real','sim']])
    stats=[r for r in read(g/'动作.csv') if r['kind']=='lateral' and r['phase']=='run']
    data=dict(maps=geometry,jobs=jobs,waves=waves,stats=stats)
    return Path(__file__).with_name('viewer.html').read_text().replace('DATA_HERE',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
if __name__=='__main__':
    dest=Path(sys.argv[1])/'巡检与步态.html'
    html=render(dest.parent)
    if not dest.exists():
        with dest.open('x') as f:f.write(html)
    require(dest.read_text()==html,'page')
    print(dest)
