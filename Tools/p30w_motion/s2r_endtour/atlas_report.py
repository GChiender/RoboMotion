"""Chinese geometry and dispatch report. Distinguish arrivals from safe early stops."""
from .atlas_sources import write,read
from .atlas_fine import refine

def report(dest,stats):
    fine=refine(dest)
    write(dest/'复查判定.json',fine)
    names=['正常','第一站后堵路','第二站封闭','第二站及回程封闭','出发前已知隔断']
    table=['|测试|三站返航|部分巡检返航|中途停止|出发前拒绝|签收站点|待补站点|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(names,stats['profiles'],strict=True):
        table.append('|'+name+'|{complete}|{returned}|{stopped}|{refused}|{visits}|{pending}|'.format(**r))
    text='\n'.join(table)
    details=read(dest,'逐图')
    short=max(details,key=lambda r:float(r['saved_m']))
    detour=next(r for r in details if int(r['new_order']))
    stopped=next(r for r in details if r['blocked']=='stopped')
    doc=f"""# P30W 巡检调度与几何通行

**{stats['families']} 个环境类别的 {stats['sites']} 张既有仿真地图都完成了三站巡检和返航。** 这是二维几何和本地 Agent 的结果。原任务加四种阻断测试共 {stats['tasks']:,} 轮，其中 {stats['completed']:,} 轮三站到齐并返航。受阻后返航或停止的工单仍有未完成站点。没有接入真机、云模型、图像识别或物理控制器。

{text}

每行均用相同的 532 张原始地图，故障不增加环境数量。首站后的临时堵路中，共有 {stats['detour_complete']} 张图仍能跑完全程，覆盖 {stats['profiles'][1]['completed_families']} 类。其中 {stats['new_order']} 张改变了剩余两站的次序。表中“第二站”指优化顺序后的下一站，保留地图中原始站号。

## 站序和通道

- 从上层巡检 SQLite 的 series_worlds 全取，和 gap_layouts、files、15 份原布局及精简几何逐一匹配。跨 8 批，保留每张图的原始尺寸、障碍矩形、起点和三个巡检点。1 cm 占据网格有 532 个不同摘要。矩形并集消除平移、轴向缩放、旋转和镜像后仍有 532 个不同摘要。这里的 123 类来自档案的 family 标签，不能外推为 123 处真实场地。
- 按原顺序共有 {stats['direct_conflicts']:,} 条站间直线不满足中心净空。沿用 0.2 m 八邻接寻路，去除可直连的中间点，每对站点共用一条可逆折线，枚举三站的六种次序并包含返航边。{stats['shorter']} 张图缩短，总里程由 {stats['input_order_m']:,.2f} m 降到 {stats['optimized_m']:,.2f} m，少走 {stats['saved_m']:,.2f} m（{stats['saving_pct']:.2f}%）。这只优化给定折线的访问顺序，不表示在连续空间全局最优。
- 机体按 0.994 m × 0.616 m 矩形外接圆估算，半径 {stats['body_radius']:.4f} m。对实际走过的 {stats['edges']:,} 条线段，以分段二次距离最小值复核整段和地图边界，最小中心净空 {stats['min_distance']:.3f} m，圆外最少留 {stats['min_distance']-stats['body_radius']:.3f} m。模型忽略腿部伸展、机体横摆偏移、制动和地面起伏，不能拿这个余量决定真机通行。

## 受阻时的处理

实际运行本地 patrol_agent 的 LangGraph 引擎、规则提案、内存 SQLite 和巡检回执。只有收到模拟授权才沿折线推进。导航、到点登记和返航逐项核对行动编号。登记只验证虚拟坐标到达，方向误差固定为零，没有证明相机可见或设备状态正常。共核对 {stats['events']:,} 个调度事件、{stats['visits']:,} 次站点签收。待补 {stats['pending']:,} 次是故障场景中的未访站点，未签收为完成。

第一站后堵路使用覆盖原路线的 0.1 m 方障碍，封闭下一站使用站心 0.3 m 方障碍，封闭回程另加横贯全图的 0.1 m 厚隔断。先停止并撤销原工单。{stats['relaunches']:,} 份替代工单重新从占用状态开始，缺少净空观测时仍然停止，之后每 250 ms 用几何核查替代路线。连续确认 2 秒后排队，再按授权执行。该时钟只检验调度顺序与等待条件，不度量行驶时间。整幅隔断另验起点和第一站位于障碍两侧，均保持可站立净空。

## 网格误差

额外复查堵路后未巡完的 55 图和站点封闭后未返航的 23 图。改用 0.05 m 四邻接网格，对每条边计算到障碍的最小距离，用每行连通区间重建路线。{fine['count']} 例中有 {fine['complete']} 例找到剩余两站和家都连通的路径。在原来停止的 {fine['trapped']} 例里，有 {fine['home']} 例找到回家路线。补查只提供可行路径的证据，没有重新派单，不上调完整巡检数。其余网格搜索失败也不能证明连续平面无路。

## 查阅样例

- {short['site']} {short['label']} 的原次序路程 {float(short['input_order_m']):.2f} m，改用 {short['station_order']} 后为 {float(short['optimized_m']):.2f} m。
- {detour['site']} {detour['label']} 在第一站后堵路，站序由 {detour['station_order']} 改为 {detour['detour_order']} 并完成返航。
- {stopped['site']} {stopped['label']} 在第二站封闭时没有从原网格找到回程，原调度在第一站停止。

[逐类](逐类.csv) · [逐图](逐图.csv) · [任务](任务.csv) · [事件](事件.csv) · [路径](路径.csv) · [站点](站点.csv) · [细网格补查](复查.csv) · [来源与复算](../README.md)
"""
    with (dest/'报告.md').open('x') as f:f.write(doc)
