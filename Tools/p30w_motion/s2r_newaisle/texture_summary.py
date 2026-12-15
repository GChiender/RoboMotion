"""Summaries separated by predeclared development and transfer layouts."""
from pathlib import Path
import json


def records(rows,width):
    q=[r for r in rows if r['width']==width]
    delay=[r['delay_ms'] for r in q if r['delay_ms'] is not None]
    lead=[r['lead_ms'] for r in q if r['lead_ms'] is not None]
    sums={k:sum(r[k] for r in q) for k in ('visible','lost','hidden','missed_hidden','unknown','consumed_lost','new_on_time')}
    return dict(split=rows[0]['split'],width=width,runs=len(q),**sums,
        delayed=sum(t>0 for t in delay),no_alarm=len(q)-len(delay),
        max_delay_ms=max(delay,default=None),measured=len(lead),late=sum(t<0 for t in lead),
        min_lead_ms=min(lead,default=None))


def summarize(root,tables,widths,write):
    rows,events,focus,extra,sources=tables
    summaries=[]
    for split in ('development','transfer'):
        group=[r for r in rows if r['split']==split]
        summaries.extend(records(group,width) for width in (0,*widths,96))
    write(root/'统计.csv',summaries)
    target=[r for r in rows if r['site']=='K632' and r['side']=='right' and r['width'] not in (96,0)]
    f=lambda val:sum(r['vote']==0 and r['side']=='right' and r['width']==val for r in focus)
    totals=dict(development='K610',transfer=31,fresh_layouts=0,camera='front',simulation=True,
           deployment=False,changed_votes=False,measured_stops=False,
           no_entry=[r['site'] for r in sources if r['entry_ms'] is None],
           front=sum(r['front'] for r in sources),negative=sum(r['negative_frames'] for r in sources),
           affected=len(events),cohorts=summaries,focus_right12_removed=f(12),
           clear_hints=sum(r['extra_clear'] for r in sources),trace='immutable')
    with (root/'摘要.json').open('x') as f0:
        print(json.dumps(totals,ensure_ascii=False,indent=2),file=f0)
    data='\n'.join('| {width} | {lost} | {hidden} | {delayed} | {max_delay_ms} | {late} | {new_on_time} |'.format(**r)
        for r in summaries if r['split']=='transfer' and r['width'] in widths)
    k='\n'.join('| {width} | {retained_ms} | {delay_ms} | {lead_ms} |'.format(**r) for r in target)
    text=f"""# K610 右缘误判与局部冻结漏报复核

**保留原复核状态。** K610 三张未知画面中，右边 12 列改用前一帧的逐列统计后，129.3 和 129.8 秒改判正常，129.9 秒仍为未知。同样的故障也可能掩盖仿真前摄画面中的红标。K632 在右缘冻结 10 列的对照下，控制端首次读到红标比原轨迹进入监测区晚 41.5 ms。这是离线反事实，没有让机器人按故障画面重新运行。

## 首次告警会推迟多少

K610 为开发图，31 张其他历史地图未用于本项选择，原控制器开发曾使用这些图。对照采用原时序分支、每图一次横穿。从原摄像头 96×54 图像提取逐列红色计数、暗像素和亮度差等统计，不生成新图像。每个横穿窗从原参考时刻减 3648 ms 到加 1440 ms，左闭右开，取该窗前最后一个 100 ms 采样作冻结来源。仅在单侧指定宽度替换统计，其余区域、原轨迹、摄影时刻和接收记录保持不变。K610 三张额外未知的对照分别使用前一帧。

原帧与旧分类器逐项核对，前置 {totals['negative']} 张阴性对照均未触发。原时序 31 张迁移图原样重放中 1171 次红标告警全部保留。整帧冻结对照中 1171 次全部丢失。以下每行 62 个对照，分母都是同一批 1171 次红标的左右两次试验。漏报只指原告警变为正常，未知独立统计，本次未出现。红标消失指红色像素计数为零。30 张图有进入时刻，共 60 个可比试验，K614 原轨迹没有进入，保留空值。

| 单侧冻结列数 | 漏报帧 | 红标消失帧 | 首报推迟组 | 最大延后 ms | 入区后首报组 | 漏报时已有新增提示的帧 |
|---:|---:|---:|---:|---:|---:|---:|
{data}

## K632 的同步证据

对每张图从 0.5 ms 机身位姿及横穿目标路径重新计算监测区首次进入时刻，核对评分表。以相对前后位置 −0.4 至 1.90 m、横向绝对值至 0.84 m 为界，坐标按原规则取两位小数。首次告警取原相机包被控制循环读取的首个 20 ms 时刻。K632 原时序首次读到红标为 11500 ms，进入监测区为 11858.5 ms。冻结右边 10 列后，拍摄于 11400、11500、11600、11700 ms 的四次红标告警转为正常。

| 右缘列数 | 首次读到红标 ms | 推迟 ms | 入区前余量 ms |
|---:|---:|---:|---:|
{k}

## 为何不直接增加停车判据

在任一侧 12 列连续两段 100 ms 逐字节不变，同时中间 72 列至少有一次变化时，仅给出局部冻结提示。在 31 张图的 12 列试验里，111 个漏报帧中有 109 帧在当时或更早已读到新增提示。这是从横穿窗开始累计的覆盖上限，提示不保证持续、及时或指向正确一侧。冻结 10 列时只覆盖 31/91。原图未注入故障时，两组共 {totals['front']:,} 张前摄帧里有 {totals['clear_hints']:,} 张原判正常也触发提示。静止边缘和前置历史都可能触发，不能将它当作独立故障真值。

本次不调整分类、控制或部署。首报延迟按原轨迹读帧，其他感知、调度和执行状态没有因故障而重新演算。不能推断实际停车距离、碰撞或真机发生率。后续应核对采集端分块帧序和独立传感器时间戳，再作端到端闭环检验。

[逐图时刻](逐图.csv) · [异常逐帧](逐帧异常.csv) · [K610 同视角](同视角.csv) · [原样提示](原样提示.csv) · [分组统计](统计.csv) · [来源哈希](来源.csv)
"""
    with (root/'报告.md').open('x') as f0:f0.write(text)
