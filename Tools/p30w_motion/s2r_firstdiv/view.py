"""A self-contained report served only from the archived CSV files."""
from .source import read,require,Path
import sys,json
def render(root):
    def load(name,cols=None):
        base=root.parent if name.startswith('redundant/') and not (root/'redundant').exists() else root
        rows=read(base/(name+'.csv'))
        return rows if cols is None else [{k:r[k] for k in cols.split()} for r in rows]
    p='redundant/正式/'
    data=dict(span=load('余量/区间','clip n prior period'),comp=load('闭环/比较'),targets=load('闭环/输出'),
      factors=load('二拍/通道'),ticks=load('余量/逐拍','clip guard n hit hip wheel'),
      jobs=load(p+'工单','site case outcome hazard frames reason legacy_reason a_missing b_missing joint_missing'),
      stop=load(p+'制动','site case world_ms confirm_ms peak_mm min_m'))
    material=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
    return Path(__file__).with_name('viewer.html').read_text().replace('__VALUES__',material)
if __name__=='__main__':
    folder=Path(sys.argv[1])
    src=render(folder)
    out=folder/'首帧与冗余.html'
    if not out.exists():
        with out.open('x') as f:f.write(src)
    require(out.read_text()==src,'view mismatch')
    print(out)
