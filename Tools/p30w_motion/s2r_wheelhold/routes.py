"""Render the per-route comparison from read-only, source-joined controller results."""
from contextlib import closing
from pathlib import Path
import sqlite3
from .roll import HERE,require
from .dispatch import DYNAMIC,SCHEDULE
from .catalog import ROOT

def render(base=HERE):
    out=['# 32 图巡检对照','',
        '每图沿用原版任务，替换轮轴摩擦模型后重新积分。按地图编号点击可读该次接点记录，按复核结果点击可读原始任务日志。统计仅含变速摩擦试验，同图对照不重复计数。','',
        '|图号|布置|离线提案|签收|复核|返航误差 mm|耗时 s|相对原版 s|动态最小间距 mm|',
        '|---|---|---|---:|---|---:|---:|---:|---:|']
    with closing(sqlite3.connect((base/'巡检.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.row_factory=sqlite3.Row
        rows=list(db.execute('SELECT * FROM wh_patrol WHERE arm=? ORDER BY site',(DYNAMIC,)))
    require(tuple(r['site'] for r in rows)==SCHEDULE[DYNAMIC],'roster')
    for r in rows:
        def ref(key):
            p=Path(str(r[key])).relative_to(ROOT)
            require('..' not in p.parts and (base/p).is_file(),'source')
            return str(p)
        completed=r['complete']
        status='通过' if r['qualified'] else ('返航后复核' if completed else '第二站拒签')
        home=f"{r['home_mm']:.1f}" if completed else '—'
        delta=f"{r['delta_ms']/1000:+.1f}" if completed else '—'
        agent={'gpt':'GPTAgent','hybrid':'混合架构'}[r['provider']]
        out.append(f"|[{r['site']}]({ref('full_receipt')})|{r['label']}|{agent}|{r['panels']}/3|[{status}]({ref('full_review')})|{home}|{r['end_ms']/1000:.1f}|{delta}|{r['gap_mm']:.1f}|")
    out+=['','未返航时仅显示停止前耗时。返航误差为机身参考点到起点的平面距离。原版在同一批地图中 32 张通过。两种提案使用不同地图，不能按本表给模型排名。','',
          'K603 和 K615 在第二站分别早于接点末包 320、520 ms 申请签收。K610 在 129.3、129.8、129.9 秒出现前摄未知帧，额外停车 4.2 秒。三张图后续任务均保留待复核。','',
          '[逐站明细](对照/逐站.csv) · [三组物理模型比较](对照/成绩.csv) · [误差和边界](轮速保持.md)','']
    return '\n'.join(out)
if __name__=='__main__':print(render(),end='')
