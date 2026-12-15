"""Reuse the immutable map viewer and attach per-arm direct evidence."""
from pathlib import Path
import json,sys
from s2r_newaisle import atlas
from .scene import require,HERE
from .score import csvrows

def render(root):
    data=atlas.pack(root)
    index=atlas.index(csvrows(root/'巡检/横穿.csv'),'site','arm','distance')
    for item in data:
        missed=[]
        for r in item['runs']:
            pair=[]
            for d in ('1.4','1.2'):
                u=index[item['site'],r['arm'],d]
                pair.append(dict(depth=round(float(u['peak_depth_mm']),2),duration=float(u['inside50_ms']),
                     entry=float(u['entry_raw_ms']) if u['entry_raw_ms'] else None,
                     lead=float(u['body_before_ms']) if u['body_before_ms'] else None,
                     mid=u['cross_mid']=='1',ok=u['qualified_depth']=='1'))
            r['pair']=pair
            if not all(g['ok'] for g in pair):missed.append(r['arm'])
        item.update(passed=not missed,rejected=missed)
    template=Path(__file__).with_name('depth.html').read_text()
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    require(len(index)==192 and template.count('@@PAYLOAD@@')==1,'maps')
    return template.replace('@@PAYLOAD@@',payload.replace('<',r'\u003c'))
if __name__=='__main__':
    root=Path(sys.argv[1])
    page=render(root)
    path=root/'巡检地图.html'
    if not path.exists():
        with path.open('x') as f:f.write(page)
    require(path.read_text()==page,'changed viewer')
    print('MATCH 32 maps / 192 crossing records')
