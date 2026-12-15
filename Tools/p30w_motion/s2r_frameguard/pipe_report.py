"""Generate the compact audit from the computed tables."""
from s2r_newaisle.texture_run import require


def describe(summary,data):
    d,c=(summary['session'][s] for s in 'DC')
    header=['|历史段|模式|原相位按时 / 交接|最优相位按时|全相位留足一拍|图龄中位 ms|比历史中位节省 ms|',
            '|---|---|---:|---:|---:|---:|---:|']
    for item in data['流水线']:
        header.append('|{session}|{mode}|{eligible_phase0} / {links}|{eligible_best_phase}|'
                      '{eligible_all_phase_reserve}|{median_age_ms:.3f}|{median_service_saved_ms:.3f}|'.format(**item))
    arms=['|开流|侧|候选交接|最紧序号|最小预算 ms|中位 ms|出队已晚|错一帧最短间隔上界 ms|',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for item in data['分路']:
        arms.append('|{epoch}|{view}|{links}|{limiting_seq}|{min_lane_plus_joint_ms:.6f}|'
                    '{p50_ms:.3f}|{already_late}|{nearest_cross_ms:.3f}|'.format(**item))
    alarm=['|历史段|正报类型|全判正报对|首判未报|其中成对数据有效|回调提前中位 μs|任一相位可早一拍|所有相位都早|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for entry in (d,c):
        for v in entry['alerts']:
            alarm.append('|{session}|{kind}|{events}|{missed_by_first}|{missed_valid_pair}|{lead_p50_us}|'
                         '{any_phase_advanced}|{every_phase_advanced}|'.format(**dict(v,lead_p50_us=v['lead_p50_us'] or '—')))
    bounds=['|开流|完整对|单路无配对|缺少完整对的序号数|同步超限对|板端余量负|假设还需 10 ms 超限|主机同速下界超限|1% 下界超限|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('D1','D7+','C1','C2'):
        items={(v['source'],v['extra_ms']):v for v in data['板端'] if v['epoch']==name}
        v=items['board',0]
        def failed(key):return items[key]['short_of_reserve']
        bounds.append('|{epoch}|{pairs}|{unpaired}|{missing_ids}|{unsynced_pairs}|{short_of_reserve}|'.format(**v)
            +f"{failed(('board',10))}|{failed(('host_floor',0))}|{failed(('host_floor_1pct',0))}|")
    require(all(x['modes'][k]['eligible_best_phase']==0 for x in (d,c)
         for k in ('native','staggered','first_either_rejected','board_compute_only')),'revisit finding')
    require(all(x['gate']['old_clear']==x['gate']['candidate_clear']==x['gate']['earlier_before_latch']==0
            for x in (d,c)),'revisit gate')
    require(all(x['shifted_within_10ms']==0 for x in data['分路']),'revisit shifted pairs')
    witness=['|开流|两机最大速率比|即使瞬时处理也来不及|最紧序号|最差余量 ms|',
             '|---|---:|---:|---:|---:|']
    for z in data['时限反例']:
        witness.append('|{epoch}|{rate_upper:.2f}|{impossible_even_immediate}|{seq}|'.format(**z)
                 +str(z['slack_without_tick_ns']/1_000_000)+'|')
    dg,cg=d['gate'],c['gate']
    return f"""# 双摄按帧交接复验

**保留 250 ms 图龄上限，原记录的双摄尚不能连续交接。** 两路各自收到就解码，按原耗时排队，在 D 常规段 5,293 次、C1 推理段 6,399 次相邻交接中，20 个相位均无一次按时。首判放行有漏报，完整判定仍然必需。推荐下一轮测板端分路处理的真实耗时，并保留原有失效锁止。

本次在 CPU 上复核本台 P30W 归档的时间戳和判定，没有推理、改权重、读写图像、调用实机或新增物理任务。历史 32 图开场在 140 ms 停止的记录来自父版。以下是两段历史回放的交接计数，无新增地图成功数。

## 双路流水线

{chr(10).join(header)}

- D 取序号 7 至 5300，对齐原巡检。C1 只取有真实回放耗时的序号 11099 至 17498。每对按原主机估计标时到各阶段的时长映回较早驱动标时，沿用最大转换余量。驱动时标并非经独立标定的光学曝光时间。实录包含主机收包和本机离线回放的处理时间，跨钟图龄有估计误差。
- 以两段起点中较晚的驱动标时为相位零点，整段平移 0 至 19 ms。上对较早标时加 250 ms 减转换余量为截止，下一对首次可消费时刻按 20 ms 向上取整。全相位留足一拍另按连续相位的保守条件算。只查时间必要条件。即使某一对按时，仍要链接有效、无异常、全判清空并连续三对满足，锁止后禁止恢复。
- native 使用历史完整交付。join_decode 和 staggered 都让两个解码工位独立排队、共享原来的单个双路推理工位。前者等双路到齐后才开始解码，后者各自到达即开始。每侧最早取原回放调度到达点，解码耗时按原 begin 至 end，推理耗时按原 infer 至 done，双侧解码和上一对推理都结束后才可开始下一对。仅省去排队以外的调度开销，不保证并发后服务耗时不变。节省列取逐对差的中位。
- first_both_rejected 和 first_either_rejected 只给错误放行的极限时间。最早一侧首判也接不上，且会遗漏完整判定的风险。host_zero_work 是原收齐后工作量归零的乐观界。board_compute_only 只收原推理耗时，忽略传输和解码。board_zero_work 只看两路出队。后两项均为必要性试算，未把原设备的传输耗时改写成测量值。

## 单侧抢先报警

原优先通道保留第一判正提示。新通道在任一侧完整策略返回之后仅补充正提示，完整成对提交仍在原 done，不发布单侧清空。单侧时间是策略函数返回标记，尚未同步 GPU 和序列化。瞬时回调给出可提前的上界，另将 100 和 1,000 μs 作为敏感性条件。迟到提示不得追溯。alarm 是任意报警，people 是近人或不确定人员提示，均以原算法全判为参照，没有独立人员真值。

{chr(10).join(alarm)}

原始完整 5,301 对 D 和 6,400 对 C1 的每一条全判和异常均由旧门逐拍复核，含启动与结束。提示试验沿用原信号回放的相位，以第一对完成时刻为零，扫描 20 个起点。D 共 {dg['ticks']} 拍，C1 共 {cg['ticks']} 拍。新增报警拍数分别为 {dg['extra_alarm_ticks']} 和 {cg['extra_alarm_ticks']}，新增人员风险拍数分别为 {dg['extra_people_ticks']} 和 {cg['extra_people_ticks']}。两场在锁止前均没有额外的提前报警拍，新旧授权均为零。未改变全判、时限、异常及锁止，不能将回调提前量解释成制动收益。C1 完整报警覆盖全段，无法用该段证明健康图放行。

## 板端分路预算

{chr(10).join(arms)}

设上一对较早驱动标时加 230 ms 再减上一对转换余量得到 D。前、后路分别在各自出队后独立工作，汇合后还要共同判定、收齐关联证据及交付。要覆盖连续相位，任一侧的独立耗时与共同耗时之和应小于等于 D 减本侧出队时刻，排队也必须计入。两侧最紧时刻可能来自不同帧。每侧只能用自身同序号图像。另把前后摄错开一帧核对，所有开流中都没有一对满足时差与标时余量合计不超过 10 ms 的要求，因此只能交错计算，不能交错配对。

{chr(10).join(bounds)}

D1 是完整开流，D7+ 是其常规子段。C1 和重启后的 C2 按开流分开，彼此不借用判定。板端计数保留启动和积压，同一开流按原序号配对。缺号包含单路无配对的序号，不能相加。相邻两对序号连续且各自同步在 10 ms 内才纳入时间筛查。主机界采用父版前五秒已发生出队和主机收齐的单调时差，假定两机同速或主机至多快 1%。超限指不能预留完整控制周期，不能解释为每个相位必然超时。主机界是有假设的下界，非单向延时实测。板端若另需 10 ms 一列仅为预算筛查。

## 即使瞬时处理也已经错过时限的反例

{chr(10).join(witness)}

这一表去掉 20 ms 预留，直接对 250 ms 检查。取当前主机收齐时间与一个已出队参考帧收包时间之差，除以两机最大速率比并向下取整，再加参考帧出队减前一对较早驱动标时及转换余量，即得到当前收齐时上一对图龄的条件下界。时限反例.csv 给出能独立重算的同机差值，未使用跨机绝对偏移。若主机时钟至多快 1%，D 常规段第 2775 对即使收齐就立即完成、立即消费，也已超出 3.426338 ms。仅重排主机端计算无法覆盖这段完整实录。速率比条件仍需独立测量。

下次补测应逐侧记录驱动、出队、独立处理完成、共同判定完成、交接、触发撤权及反馈时间，并保留跨钟误差界。先核对前后路最紧帧，再用新开机段验证时序、识别和停车。本次没有证据支持放宽时限或跳过原有任一环节。

复核执行本目录上一层的 replay.sh verify。流水线、分路、板端、提示、锁止、时限反例六张表均为确定性重算，输入来自既有回放记录与双摄索引。
"""
