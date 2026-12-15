"""Offline report without source images or personally identifying metadata."""


def render(d,windows):
    t=d['tests']
    a=t['latest_pause']
    low=t['latest_clean']
    b=t['fifo_pause']
    rec=[q for q in windows if q['silent_or_link']=='link']
    rows=['# P30W 双摄积压与恢复复核','',
        f"**固定停顿下，取最新完整帧对后，交付时有效 {a['eligible']}/576，顺序处理 {b['eligible']}/576。"
        f"决策拍有效率分别为 {a['pct']}% 和 {b['pct']}%。** "
        f"两次主机负载不同。固定同一批耗时重算，交付有效从 {t['cost_fifo_pause']['eligible']} 对变成 "
        f"{t['cost_latest_pause']['eligible']} 对。连续有效最多 {max(q['longest'] for q in t.values())} 拍。"
        "新策略可以减轻排队，仍不能支持连续通行。",
        '',
        '## 原速回放实测','',
        'D 场序号 4473 至 5048，每组从历史主机收完 JPEG 的相对时刻开始，四组均核对两路共 1,152 帧的原始 SHA256。'
        '每组只运行一次，执行顺序如下。进程限四核，GPU 为 RTX 4090。第一和最后一组均处理全量，完整匿名输出与历史 V10 复核一致。'
        '另两组主动跳帧后重置 V10 跟踪与自运动状态，并实际重跑后续图像。未改识别权重、分辨率或 250 ms 图龄限制。','',
        '|实际策略|送入模型|跳过|结果超龄|交付有效|队列中位 ms|推理中位 ms|图龄中位 / P95 ms|决策有效|最长有效拍|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    labels={'fifo_clean':'顺序，无停顿','latest_clean':'最新，无停顿','latest_pause':'最新，有停顿','fifo_pause':'顺序，有停顿'}
    for name,title in labels.items():
        x=t[name]
        rows.append(f"|{title}|{x['inferred']}|{x['dropped']}|{x['expired']}|{x['eligible']}/576|{x['queue_ms']:.2f}|"
                    f"{x['service_ms']:.2f}|{x['median_ms']:.2f} / {x['p95_ms']:.2f}|{x['pct']}%|{x['longest']}|")
    rows.extend(['',
        '投递与解码使用独立线程。推理只看到当时已解码齐、同序号的前后相机对，禁止将新单侧拼到旧对。'
        '新策略在每次选择时保留最新完整一对，距截止不足 80 ms 则跳过。80 ms 是依历史约 72 ms 中位服务时间向上预留的计算预算，'
        '完成后再按实际图龄复核。受扰组从首次主机收图后 0.4、12、24、36、48 秒起各暂停调度 500 ms，允许在途推理完成。',
        '',
        f"受扰最新组跳过 {a['dropped']} 对，其中已有更新对 {a['replaced']}，超过截止 {a['too_old']}，余量不足 {a['reserve']}，"
        f"跟踪重置 {a['resets']} 次。无停顿组跳过 {low['dropped']} 对。队列中位数只统计实际进入推理的对。"
        '按较老侧的原标时估计图龄，并加双路最大时钟采样余量。不将 V4L2 标时视为已校准物理曝光。',
        '',
        '## 跳帧丢失了哪些信息','',
        f"冻结 V10 的参考输出有 {d['ref_alarm']} 对报警，{d['ref_person']} 对含近段或不确定人员。"
        '各项有重叠。没有本场逐帧人工真值，表中只判断与原输出的一致性。','',
        '|实测|未送检的原报警 / 人员风险|已送检的原报警消失 / 新增|已送检人员风险消失|变更的单侧输出|交付有效且保留的原报警 / 人员风险|',
        '|---|---:|---:|---:|---:|---:|'])
    for name,title in labels.items():
        x=t[name]
        rows.append(f"|{title}|{x['skipped_ref_alarm']} / {x['skipped_ref_person']}|{x['lost_alarm']} / {x['added_alarm']}|"
                    f"{x['lost_person']}|{x['changed_sides']}|{x['timely_ref_alarm']} / {x['timely_ref_person']}|")
    rows.extend(['',
        '已送检的人员与报警按两路取或。变更单侧输出包括自运动匹配状态。跳过、迟到与无告警分别记录，'
        '缺少判定的帧不能作为净空证据。原始数据没有删除。',
        '',
        '## 固定相同耗时的对照','',
        '分别用本轮两组顺序运行及上一轮积压异步记录。每个来源固定每对解码齐时刻和逐帧服务成本，'
        '以候选帧的实际成本递推完成时刻，只按当前时刻已完成的输入调度。丢弃后不再计该对服务时间。'
        '不预测跳帧导致的模型状态、重置开销或识别内容变化。调度线程无额外唤醒开销，故与实际顺序运行也可略有不同。','',
        '|耗时来源|顺序有效 / 最新有效|顺序有效拍 / 最新有效拍|最新跳过|',
        '|---|---:|---:|---:|'])
    for key,text in [('clean','本轮无停顿'),('pause','本轮有停顿'),('busy','上轮积压')]:
        left,right=t['cost_fifo_'+key],t['cost_latest_'+key]
        rows.append(f"|{text}|{left['eligible']} / {right['eligible']}|{left['pct']}% / {right['pct']}%|{right['dropped']}|")
    rows.extend(['',
        '## 失联拒绝和恢复','',
        '额外在四条实测输出上分别注入五次独立的显式失联，每次从原始状态重放至断点。失联 500 ms，'
        '恢复前不得引用任何历史结果，恢复后拒绝采样早于重连的在途输出。下表统计自重连至连续三对新观测在交付瞬间合格的耗时。'
        '三对之间仍可能过期，不能据此认定决策持续有效。未恢复表示该观察窗口内没有恢复。','',
        '|实际策略|五个断点的恢复耗时 ms|重连后抵达的旧对|误接纳旧对|',
        '|---|---|---:|---:|'])
    for name,title in labels.items():
        seq=[q for q in rec if q['test']==name]
        detail='、'.join('未恢复' if q['third_ms'] is None else f"{q['third_ms']:.1f}" for q in seq)
        rows.append(f"|{title}|{detail}|{sum(q['old_arrivals'] for q in seq)}|{sum(q['accepted_old'] for q in seq)}|")
    rows.extend(['',
        f"20 次注入共 {sum(q['blocked_ticks'] for q in rec)} 个离线决策拍，全部拒绝。"
        f"另在实际有效时标上逐侧破坏同步、时间或传感器关联，{d['negative_controls']} 个反例均被拒绝。"
        f"还以已取得许可的合成正对照起步，15 类故障分别覆盖 20 种相位，{d['cases']} 组出现 {d['unsafe']} 次违规。"
        '显式失联当拍撤销。静默断流只能等证据到期，最后有效数据截止为 2750 ms，最迟 2770 ms 检出。'
        '合成对照必须恢复正常证据且独立净空连续满 2 秒，才能重新满足条件。',
        '',
        '本场没有外部净空证据，实测各臂均未放行。即使假设外部净空持续为真，仍没有满足连续证据的时段。'
        '所有结论仅针对离线布尔判定，未接设备，未下发动作，未验证实际网络心跳或制动可靠性。',
        '',
        '同序号双路板时差 ≤10 ms，较老图龄及输出间隔 ≤250 ms。IMU、关节反馈、MIT 的关联年龄和前一板时间隔上限分别为 10、4、4 ms，'
        f"上一主机间隔 ≤20 ms。原始引用异常序号为 {d['links']}。跳帧即中断旧证据，重置后的首对不计有效。"
        '先验时钟映射使用每帧之前已收到的 IMU 估计。候选检查在结果就绪后执行，未把离线审核计算计入端到端耗时。'
        '窗口从首张主机收完至末张收完再加 250 ms。把 20 种相隔 1 ms 的决策相位合并计数。','',
        '[实测及复算汇总](汇总.csv) · [逐对时标](逐对.csv) · [恢复](恢复.csv) · [合成故障](故障.csv) · [原时标反例](时标反例.csv) · [来源与统计](核验.json)',''])
    return '\n'.join(rows)
