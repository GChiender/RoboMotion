"""Cross-check original atlas identities and current route evidence without launching simulation."""
from contextlib import closing
from collections import defaultdict
import json,sqlite3,sys
from .source import HERE,sha,require

def report():
    path=HERE/'巡检.sqlite3'
    require(sha(path)==json.loads((HERE/'回读.json').read_text())['sqlite_sha256'],'index digest')
    atlas=HERE.parents[1]/'task_p30w_s2r_gapstudy/main/巡检地图.html'
    rooms=json.JSONDecoder().raw_decode(atlas.read_text().split('const rooms=',1)[1])[0]
    with closing(sqlite3.connect(path.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        rows=list(db.execute("""SELECT w.site,w.family,w.label,w.shape_sha256,w.grid_cm,
           r.qualified,r.visits,r.revoked FROM aisle_worlds w LEFT JOIN ahead_map r ON w.site=r.site
           ORDER BY w.family,w.site"""))
    require(len(rows)==len(rooms)==len(set(r[3] for r in rows))==len(set(r[4] for r in rows))==532,'layout count')
    require(set(rooms)=={r[0] for r in rows},'map keys')
    families=defaultdict(list)
    ran=set()
    for key,family,label,shape,grid,qualified,visits,revoked in rows:
        r=rooms[key]
        require([r[k] for k in ('site','family','label','shape','grid_cm')]==[key,family,label,shape,grid],'atlas mismatch '+key)
        if qualified is not None:
            require((qualified,visits,revoked)==(1,3,1),'incomplete '+key)
            ran.add(key)
        families[family].append((key,label))
    require(len(families)==123 and len(ran)==32,'coverage changed')
    lines=['# 巡检环境目录 · P30W-C0-HW0D3','',
          '[查看本轮轨迹](先到计算.html) · [搜索全部地图](../../task_p30w_s2r_gapstudy/main/巡检地图.html) · [验收](验收.md)','',
          '地图册和本地数据库中共有 **123 类、532 个布局**，逐项核对了编号、类别、名称、形状摘要和厘米网格摘要。地图册默认显示历史试验，选择“全部环境”后可按编号或类别检索平面图。本轮成绩以本页和本轮轨迹为准。','']
    for selected,title in [(True,'本轮参加巡检和中断测试'),(False,'本轮未重复测试')]:
        groups=[(k,v) for k,v in families.items() if any((key in ran)==selected for key,_ in v)]
        count=sum(sum((key in ran)==selected for key,_ in v) for _,v in groups)
        require((len(groups),count)==((8,32) if selected else (115,500)),'mixed families')
        lines.extend([f'## {title} · {len(groups)} 类 {count} 图',''])
        if selected:
            lines+=['每图独立启动，均确认三站并返航。相同地图注入交付中断后，任务均被撤销。本轮覆盖 32 张地图，既有排班候选范围为 28 张。','']
        lines+=['|类别|图数|地图编号和名称|','|---|---:|---|']
        for family,items in groups:
            examples='、'.join(key+' '+label for key,label in items)
            lines.append(f'|{family}|{len(items)}|{examples}|')
        lines.append('')
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    f=HERE/'环境目录.md'
    doc=report()
    if sys.argv[1:]==['build']:
        with f.open('x') as out:out.write(doc)
    else:require(doc==f.read_text(),'stale family list')
    print('MATCH atlas 532 layouts / 123 families, current batch 32 / 8')
