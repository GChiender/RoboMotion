"""Separate evidence validity, stop behaviour and adapter continuity."""
from .link import CASES

NAMES={'outbound':'第一站后前行','pivot':'第二站后转向','home':'归位最后一段'}


def ext(rows,key):
    xs=[r[key] for r in rows]
    return [min(xs),max(xs)] if xs else []


def report(rows,faults,images):
    good=[r for r in rows if r['verified']]
    valid=[r for r in faults if r['verified']]
    failed=[r['source'] for r in rows if not r['verified']]
    anomaly=[r['source'] for r in good if r.get('adapter_consistent') is False]
    totals={k:sum(r[k] for r in good) for k in ('events','samples','receipts','panels','alarms')}
    groups={}
    table=[]
    for case in CASES[1:]:
        group=[r for r in valid if r['case']==case]
        if not group:
            continue
        bounds={key:ext(group,key) for key in ('trigger_ms','stop_ms','stop_dist_m','peak_abs_deg','stop_seen_ms',
                                                'remaining_plan_m','nominal_remaining_m','remaining_actions',
                                                'v_mps','omega_rad_s')}
        groups[case]=dict(count=len(group),**bounds)
        def interval(key,scale=1.,digits=2):
            labels=[f'{x*scale:.{digits}f}' for x in bounds[key]]
            return '–'.join(dict.fromkeys(labels))
        distance_mm=max(bounds['stop_dist_m'])*1000
        distance_label='小于 0.001' if 0<distance_mm<.001 else f'{distance_mm:.3f}'
        table.append('|'.join(['',NAMES[case],str(len(group)),interval('trigger_ms',.001,1),interval('stop_ms',1,0),
                              interval('stop_seen_ms',1,0),distance_label,
                              f"{max(bounds['peak_abs_deg']):.2f}",interval('remaining_plan_m'),
                              interval('nominal_remaining_m'),'']))
    nominal=[r for r in good if r['case']=='nominal']
    dup=sum(not r['duplicate_cursor_ok'] for r in valid)
    missing=sum(not r['restart_action_id_ok'] for r in valid)
    granted=sum(r['granted_after'] for r in valid)
    peak=max(valid,key=lambda x:x['peak_abs_deg']) if valid else None
    report=dict(model='SE2',device=False,authorized=False,jobs=len(rows),verified=len(good),failed=failed,
                completed=len(nominal),stopped_review=len(valid),panels=len(images),totals=totals,
                locked=sum(r['restored_locked'] for r in valid),post_loss_grants=granted,
                duplicate_cursor_errors=dup,restart_action_id_errors=missing,
                adapter_continuity_ok=len(valid)-len(anomaly),adapter_anomalies=anomaly,
                home_error_m=ext(nominal,'home_error_m'),phases=groups)
    example=''
    if peak:
        site,case=peak['site'],peak['case']
        example=(f"余转绝对值最大的一条是 [{site} · {NAMES[case]}](轨迹/{site}-{case}.jsonl)。失联时角速度"
                 f" {peak['omega_rad_s']:+.3f} rad/s，角度偏移峰值 {peak['peak_abs_deg']:.2f}°，"
                 f"首次停稳用了 {peak['stop_ms']} ms。停距不能体现机身旋转扫过的空间。")
    text=f"""# P30W 平面巡检失联复盘

32 张图，每图 1 次正常任务，3 次分相失联。正常返航完成 {len(nominal)} 次。另有 {len(valid)} 次失联中止，等待人工复核，复核期间新增许可 {granted} 次。重启后，适配器未能准确还原待核动作的记录有 **{len(anomaly)} 条**。

原始数据与预定调度行为核验通过 {len(good)}/{len(rows)} 条，核验失败 {len(failed)} 条。正常任务的点检与返航均经上一轮记录逐条比对。状态交接另行评价。

## 断链时机与停车

|触发相位|条数|触发时刻 s|停稳 ms|调度确认 ms|最大停距 mm|最大余转 °|停稳后计划余程 m|对照实走余程 m|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

{example}

各场景使用同图同路线。第一站签收后，第二段首次前行超过 0.15 m/s 时失联。第二站签收后，第三段首次转速绝对值超过 0.5 rad/s 且前行速度绝对值小于 0.005 m/s 时失联。第三站签收后，在最后 1 m 归位动作内首次前行超过 0.15 m/s 时失联。所有条件使用当时的模拟反馈。失联前与正对照逐帧核对动作、签收和位姿。

20 ms 记录一次状态，100 ms 更新控制，200 ms 检查调度。失联在观测帧触发，停稳需连续 10 帧满足平移和角速度绝对值分别低于 0.005 m/s 和 0.035 rad/s。停距按失联点到首个停稳点的直线距离计算，余转为失联后角速度积分绝对值的峰值。计划余程从停稳位置经剩余目标算到家，对照余程从触发时刻沿正常轨迹算到家。两者起点和计算口径不同。

## 恢复时的状态缺口

断链 2 s 后恢复连接，再过 2 s 重启调度器、读取 SQLite 并重放重启前最后一条观测，随后再观察 3 s。{len(valid)} 次通过停稳和撤权核验的中止任务均保持 REVIEW。数据库保留进度和未签收的动作，未发人工解除、补签或自动续跑指令。

适配器状态连续性单列检查。{dup} 条在重启后收到重复观测时报告的动作序号与账本不一致，{missing} 条在新观测中缺少账本记载的待核动作编号。两项重叠，共 {len(anomaly)} 条状态交接未通过。原适配器在新建时从序号 0、空动作开始，后台对重复观测只返回去重状态。新观测可读回序号，但历史动作未重新获批，因此接口没有还原原动作编号。禁止据此把第一个导航点当作续跑目标，或把未签收动作当作完成。

## 可核查记录

- [任务明细](明细.csv) 的 verified 表示证据和该任务预定行为通过核验。中止和完成分列，交接缺陷看 adapter_consistent。
- [失联逐项记录](失联.csv) 保存触发速度、撤权、停稳、余程、重连、重启和状态缺口。[点检记录](点检.csv) 含 {len(images)} 次同源合成面板观测，含重复任务的前段。
- [汇总](汇总.json) 与 [冻结设计和摘要](设计.json) 可用于回读。明细 source 指向一条任务 JSONL，每行包含 name、sha256、data。将 data 先 Base64 解码再 gzip 解压，校验 SHA256 即可恢复任务 JSON、SQLite 或 PNG。SQLite 中本机运行耗时可随重演变化。

仅离线 LangGraph 和 SE2，使用本地规则提供候选方案。失联由本地调度循环显式报告，模拟时钟保持运转。未测无观测、云端模型掉线、普通网络发现时延或真实硬件停车表现。平移动力学采用假设参数，转向沿用项目模型。未测试真实视觉，也未授权部署。
"""
    return report,text
