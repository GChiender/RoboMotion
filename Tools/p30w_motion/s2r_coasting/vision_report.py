"""Offline Chinese report for direct frame evidence and latched warnings."""
def render(x):
    data={q['test']:q for q in x['summary']}
    names={'fifo_clean':'逐对，无停顿','latest_clean':'最新，无停顿','latest_pause':'最新，有停顿','fifo_pause':'逐对，有停顿'}
    a=data['tap_latest_pause']
    b=data['tap_fifo_pause']
    c=x['ceiling']
    fixed=x['fixed_10hz']
    lines=['# 双摄预警能否维持巡检','',
       f"**已有预警可以保持，完整结果无法逐拍交付。** 受扰时取最新完整对，原 {a['ref_alarm']} 对 V10 报警中，"
       f"仅等完整结果有 {a['timely_full']} 对在 250 ms 内收到。使用同一次推理的首级正向预警后有 "
       f"{a['timely_any']} 对，增加 {a['extra']} 对。首级不提供净空。"
       f"预留下一拍、要求新结果的时序机会仅占 {a['new_pct']:.3f}%，逐对处理为 {b['new_pct']:.3f}%。"
       '不能用预警增加替代通行验证。','',
       '## 从现有收图节奏估算极限','',
       f"D 场序号 4473 至 5048，按两侧 JPEG 都读完的主机时刻计算，{c['observed_hz']:.4f} 对/秒。"
       f"首末次收齐之间至少有 {c['minimum_ticks']} 个 20 ms 决策拍，最多 {c['pairs']} 对新图。"
       '即使解码、推理、任务调度都瞬时完成，每个决策拍获得新结果仍不可能。','',
       f"仅按时间预算复用上一对，{c['windows']} 次交接中有 {c['gap_250']} 次在新图收齐前就超过 250 ms。"
       f"最差差 {-c['worst_headroom_ms']:.2f} ms。按 20 种整数毫秒决策相位，"
       f"{c['250']['continuous_phases']} 种恰好避开所有空档。为下一决策拍预留 20 ms 后，"
       f"有 {c['gap_230']} 次余量不足，所有相位都有空档。"
       f"若只把较早侧标时改为等间隔 100 ms，保留每对实测传输、双路时差与时钟采样余量，"
       f"相应不足次数为 {fixed['gap_250']} 和 {fixed['gap_230']}。这组 10 Hz 为时钟敏感性计算，未改变设备帧率。",
       '',
       '## 真实 JPEG 上的提示与漏报窗口','',
       '本次四组实际离线推理都使用同一套冻结 V10。前后相机在同一批次运算，任一侧首级发现风险即可先提示。'
       '完整结果和首级以各自就绪时刻计，按较老侧估计源时刻加校时余量检查 250 ms 图龄。'
       '下表只计在对应帧收到的结果，不计沿用的旧报警。提前量取每组中完整链有报警的配对，未提前的计零。','',
       '|实际回放|跳过|完整链及时报警|加首级及时报警|完整链及时人员风险|加首级及时人员风险|提前中位 ms|',
       '|---|---:|---:|---:|---:|---:|---:|']
    for mode,title in names.items():
        q=data['tap_'+mode]
        lines.append(f"|{title}|{q['skipped']}|{q['timely_full']}/{q['ref_alarm']}|{q['timely_any']}/{q['ref_alarm']}|"
                     f"{q['full_person']}/{q['ref_person']}|{q['early_person']}/{q['ref_person']}|{q['lead_median_ms']:.2f}|")
    lines.extend(['',
        f"受扰最新组有 {a['dropped_alarm']} 对原报警画面没有送检，含 {a['dropped_person']} 对人员风险。"
        f"跳过当时 {a['already_held']} 对已有旧报警待复核，其中 {a['prior_unexpired']} 对仍有未过期的旧报警。"
        '旧报警只用于维持停止，不能代替对当前画面的识别。'
        f"按连续原报警序号分段，{a['alarm_episodes_hit']}/{a['alarm_episodes']} 段有及时提示，"
        f"首帧及时 {a['alarm_onsets']} 段。人员风险分别为 {a['person_episodes_hit']}/{a['person_episodes']} 与 "
        f"{a['person_onsets']}/{a['person_episodes']}。段内及时只要求某张图自己的时龄达标。"])
    for q in x['missed']:
        label='报警' if q['type']=='alarm' else '人员风险'
        delay='未收到及时结果' if q['first_latency_ms'] is None else f"过了 {q['first_latency_ms']:.2f} ms 才收到段内首个时龄合格的提示"
        lines.extend(['',f"- {label}序号 {q['start']} 至 {q['end']}，从原首帧估计标时起{delay}。"])
    lines.extend(['',
        '参考输出是同场既有 V10 的判断，回放调度和告警处理结束后才用于评分。没有新增人工标签。'
        '人员风险含近段和位置不确定。标时与主机时轴沿用因果 IMU 估计，真实物理曝光及人物首次进入视野均未独立测定。',
        '',
        '## 时序与许可分开核对','',
        '|来源和策略|完整有效对 / 576|250 ms 复用|预留 20 ms|当拍新交付且有余量|最长连续新交付|',
        '|---|---:|---:|---:|---:|---:|'])
    for prefix,title in [('prior','上轮'),('tap','本轮')]:
        for key,mode in names.items():
            q=data[prefix+'_'+key]
            lines.append(f"|{title} · {mode}|{q['full_eligible']}|{q['carry_pct']:.3f}%|{q['reserve_pct']:.3f}%|"
                         f"{q['new_pct']:.3f}%|{q['new_longest']} 拍|")
    lines.extend(['',
        '每组只有一次运行，主机负载不同。首级提示的增量比较只用本次各组内部的同一批推理。'
        '上轮复核原始输出，本轮重做主机原速投递与逐侧计时。受扰组在 0.4、12、24、36、48 秒起各暂停接收新推理任务 500 ms。'
        '取最新策略在解码齐后按已完成顺序取最新帧对，剩余预算不足 80 ms 时跳过。跳帧重置跟踪，首个恢复对不算有效。','',
        '时序统计从首张原图收完至末张收完后 250 ms，合并 20 个整数毫秒相位。双路时差 ≤10 ms，'
        'IMU、关节反馈和 MIT 指令关联年龄及上一板时间隔分别 ≤10、4、4 ms，引用主机间隔 ≤20 ms。'
        '新交付还检查本拍的断流和缺对事件，未把上一次结果重新标时。调度另要求独立净空、无风险和没有历史挂起。'
        '三种机会率均为时序诊断，不代表通过许可。',
        '',
        '## 恢复与故障注入','',
        '下表列出每次暂停结束后到连续第三个完整合格交付的毫秒数，只选恢复后新采样。未恢复表示在下个暂停或记录末端前没有连续三对。'
        '交付恢复后仍不得沿用旧许可。','',
        '|本轮策略|0.4 s|12 s|24 s|36 s|48 s|','|---|---:|---:|---:|---:|---:|'])
    for key in ('latest_pause','fifo_pause'):
        values=[q['third_ms'] for q in x['recovery'] if q['test']=='tap_'+key]
        lines.append('|'+names[key]+'|'+'|'.join('未恢复' if v is None else f'{v:.1f}' for v in values)+'|')
    lines.extend(['',
        f"实录窗口有 {len(x['faults'])} 次遥测时限异常。回放每 20 ms 核对时序，按 200 ms 及新风险状态调用本地内存任务图。"
        f"每组无独立净空输入，共调用 {x['calls']} 次，获得许可 {x['permits']} 次。"
        '首级、完整结果、跳过、迟到与失联事件只在相应时刻被消费，迟到的正向警告也留待复核，后来的无报警结果不能删除。','',
        f"为验证正在执行时的撤销，另以 20 ms 新结果和独立净空的合成正对照开场。13 类故障乘 20 种相位共 {x['positive']} 次，"
        f"均先拿到模拟许可，故障在当拍发出停止。恢复输入后再尝试 {x['retries']} 次，误放行 {x['challenges']} 次。"
        '覆盖首级预警与完整阴性同拍、过期正向报警、重复利用、缺侧、序号异常、失联、掉帧、缺净空和时钟等情形。'
        '此处未验证人工解除或实体制动。全程没有连接机器人、摄像头或网络服务。','',
        '[汇总](汇总.csv) · [逐对](逐对.csv) · [分段](分段.csv) · [逐拍](逐拍.csv) · [恢复](恢复.csv) · [任务图](任务图.csv) · [故障](故障.csv) · [来源与时序](核验.json)',''])
    return '\n'.join(lines)
