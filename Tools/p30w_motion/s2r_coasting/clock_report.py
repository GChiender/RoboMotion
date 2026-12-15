"""Readable explanation of the frozen dual-clock comparison."""


def report(info,probes,chosen,onsets,controls):
    rows=info['timing']
    blank={q['test']:q for q in rows if q['mode']=='blank'}
    real={q['test']:q for q in rows if q['mode']=='local'}
    strict={q['test']:q for q in info['risks'] if q['mode']=='strict'}
    extra={q['test']:q for q in info['risks'] if q['mode']=='carry'}
    names={prefix+'_'+tag:who+' · '+key for prefix,who in [('prior','上轮'),('tap','预警轮')]
           for tag,key in [('fifo_clean','逐对'),('latest_clean','最新'),('latest_pause','最新停顿'),('fifo_pause','逐对停顿')]}
    issued=len(probes)
    conflicts=sum(q['alarm'] for q in probes)
    lost=sum(q['person'] for q in probes)
    bracket=sum(q['bracket'] for q in probes)
    orig=sum(q['alarm_in_cycle'] for q in strict.values())
    opportunities=sum(q['opportunities'] for q in strict.values())
    first=[q for q in onsets if q['kind']=='alarm' and q['seq']==4496]
    sample=next(q for q in chosen if q['test']=='tap_latest_pause' and q['ms']==35655)
    lines=['# 每 20 ms 复核，视觉到达时更新','',
        '**不建议把未过期旧图作为继续运动的充分条件。** 用同一段 576 对真实画面形成的 8 条时间轴，'
        '即便移除全部报警、假定外部净空持续成立，也没有一组能把同一许可延续到下一次有效交付。'
        f"最长只覆盖 {max(v['longest_ms'] for v in blank.values())} ms。"
        f"局部试验额外延续的 {issued} 拍里，{conflicts} 拍与后验图像报警冲突，{lost} 拍涉及近段或位置不确定人员。",
        '',
        '这些是主动给定运行前提的离线反例。真实实录没有独立净空证明。保留历史挂起、不重启任务时，'
        f"许可为 {info['without_independent_proof']}。没有连接或控制机器狗。",'',
        '## 同一时序下能否续接','',
        '两版都只接受同序号双路结果，沿用双路 10 ms 同步、三路关联、250 ms 最大图龄和 20 ms 下一拍余量。'
        '严格版每拍要新结果，双速率版只在原许可还有效时复查同一凭证。旧图不能产生新证据或刷新到期时刻。'
        '已收到警告、掉帧、时钟异常、独立净空缺失或失联都优先否决。','',
        '下表对照只合成“无物体与独立净空”，没有加快原来的交付。每条时间轴检查全部 20 个整数毫秒相位。'
        '假设在每个新合格交付点可单独开始局部测试，统计首次消费、沿用和无中断接上下一对的次数。'
        '计数叠加了相位，同一个图像对可以出现在不同相位的独立试验。','',
        '|运行条件|新凭证|额外沿用拍|接上下一对|最长覆盖 ms|连续满 2 s|',
        '|---|---:|---:|---:|---:|---:|']
    for name,title in names.items():
        q=blank[name]
        lines.append(f"|{title}|{q['receipts']}|{q['held']}|{q['bridges']}|{q['longest_ms']}|{q['two_seconds']}|")
    lines.extend(['',
        '## 已在运行时的局部反例','',
        '在每个新合格结果到达时，单独假设任务此前已复核且已获许可，外部净空一直为真。'
        '先按结果抵达时刻做判定并保存，之后才查原始逐帧 V10 结果。'
        '按各相机自己的估计源时刻，分别取该拍最新的参考状态，并查到下一拍前是否又出现报警。'
        '任一侧报警即标为冲突，所有分母都包括当时本可以继续的拍，没有只选困难场景。','',
        '|运行条件|严格版冲突 / 候选|额外冲突 / 续拍|其中人员风险|额外续用涉及不同图对|',
        '|---|---:|---:|---:|---:|'])
    for name,title in names.items():
        q=extra[name];v=strict[name]
        count=lambda x:'无候选' if not x['opportunities'] else f"{x['alarm_in_cycle']} / {x['opportunities']}"
        lines.append(f"|{title}|{count(v)}|{count(q)}|{q['person_in_cycle']}|{q['unique_receipts']}|")
    lines.extend(['',
        f"全部 {issued} 个额外续拍分别用两个独立内存任务图重跑。严格版均停止，双速率版均继续，到下一拍均停止。"
        f"在出现报警冲突的续拍中，{bracket} 拍的整个 20 ms 被同一相机相邻两个阳性标时包围。"
        '这增强了时序反例的依据，仍不能将两个采样之间的实际环境当成已知。'
        '所有额外续拍都在先前报警之后，若未独立复核、仍保持原挂起，不会产生这些机会。','',
        f"例如预警轮最新停顿组，从第一张收齐起 {sample['ms']} ms，原序号 {sample['seq']} 的凭证仍有 "
        f"{(sample['expiry_ns']-sample['decision_ns'])/1e6:.2f} ms，能覆盖下一拍。"
        f"后摄序号 {sample['video0_seq']} 的参考报警标时已过去 {sample['source_lead_ms']:.2f} ms，"
        f"当时还要等 {sample['next_notice_ms']:.2f} ms 才会收到下一个风险提示。",'',
        f"严格版也有 {orig}/{opportunities} 个局部候选拍与参考风险冲突。"
        f"首次参考报警序号 4496 的源标时到各自首个报警提示之间，仍有 {sum(q['after_onset_base'] for q in first)} 个严格候选拍发生冲突，"
        f"额外续拍冲突 {sum(q['after_onset_carry'] for q in first)} 个。"
        '报警首帧没有到达之前，新收到的可能仍是几帧前的画面。','',
        '上轮与预警轮都是同一段实录上的排队复验，图像参考来自冻结 V10，非独立人工标签。'
        '标时使用既有因果映射，真实曝光时刻未标定。风险计数是诊断条件下的模型冲突，不能解释为事故次数、碰撞概率或真机误放行率。',
        '',
        '## 正对照与边界','',
        '为排除程序无条件拒绝，用完全合成的 100 ms 更新间隔、固定交付图龄和独立净空，逐相位复验。'
        '每次检查只延长一个 20 ms 周期，证据必须覆盖到下一个周期的起点。','',
        '|固定交付图龄 ms|持续至 2.48 s 的相位 / 20|','|---:|---:|'])
    for age in [130,131,132,150,230,231]:
        q=sum(x['active_before_fault'] for x in controls if x['age_ms']==age and x['case']=='normal')
        lines.append(f'|{age}|{q}|')
    lines.extend(['',
        '例如交付时 132 ms 龄，最迟相位在下一次更新前 1 ms 发起检查。届时图龄 231 ms，已不足以覆盖下一拍。'
        '另测静默中断、失联、临时报警、重复、跳序和缺少独立净空。中断后不得自动恢复。'
        '合成结果用于说明时间条件，不作为真实相机性能或设备设定。','',
        '[时间覆盖](时效.csv) · [风险统计](风险.csv) · [候选拍](候选拍.csv) · [报警首帧](边沿.csv) · [图内复核](图内复核.csv) · [正对照](正对照.csv)',''])
    return '\n'.join(lines)
