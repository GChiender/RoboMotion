"""Chinese report for the offline timing experiment."""


def render(d):
    group = d['summaries']
    tot = group['total']
    full = tot['full']
    refs = tot['archive']
    data = d['wall_time']
    cam = data['replay']['cameras']
    counts = data['replay']['pairs']
    ann = d['labels']
    main = ann['main']
    restart = ann['restart']
    rows = ['# P30W-C0-HW0D3 双摄时序与横穿预算',
        '',
        f"**按原停稳耗时，{tot['tasks']} 项中单靠首次视觉触发，及时停稳 {tot['original_rgb']} 项。** "
        f"即使把该帧的识别和传输时间都降到零，最接近的一项仍差 {-tot['zero_best_ms']:.1f} ms。"
        f"保留原仿真测距后，{tot['original']} 项能及时停稳，均来自扩大探测、横穿 0.8 m/s。"
        "应先争取更早的有效触发点，并在改动后重跑闭环。只加快网络推理无法填补这批试次的余量。",
        '',
        '## 真实画面复核',
        '',
        f"{d['device']} 离线重跑冻结 V10。D 场 4473 至 5048 共 576 对，旧场 4222 帧，"
        '共 5374 帧均按 JPEG 校验值、镜头、分段、帧索引和序号匹配。旧场完整输出及自运动字段与历史结果相同，'
        'D 场核对两级匿名输出，原速回放另核对回退和自运动有效位。未重新训练。',
        '',
        f"旧场协议按时间窗分段。主集 96 张，{main['positive_frames']} 张有人。按 IoU ≥ 0.5 一对一匹配，"
        f"{main['boxes']} 个标注框命中 {main['matched']} 个，召回 {100*main['matched']/main['boxes']:.2f}%"
        f"（原协议要求至少 95%），漏 {main['missed']} 个，未匹配预测 {main['unmatched']} 个，"
        f"另有 {main['ignored']} 个匹配忽略框。后摄 {ann['video0']['hits']}/{ann['video0']['boxes']}，"
        f"前摄 {ann['video2']['hits']}/{ann['video2']['boxes']}。"
        f"占道标注 {main['occupied']} 张中 {main['occupied_alarm']} 张有报警，"
        f"按首个人框关联，{main.get('occupied_near_in_lane',0)} 张近段，{main.get('occupied_uncertain',0)} 张不确定。"
        f"明确畅通的 {main['clear']} 张中有 {main['clear_alarm']} 张报警。"
        f"主集静态障碍命中 {main['tp']}/{main['obstacle']}，误报 {main['fp']}。"
        f"重启补集 30 张只评静态障碍，命中 {restart['tp']}/{restart['obstacle']}，误报 {restart['fp']}。"
        '稀疏标注已经用于过往检查，无法作为全新场地或连续横穿事件的独立验证。',
        '',
        f"D 场 {counts['people']} 对报人，{counts['near']} 对近段，{counts['uncertain']} 对不确定，"
        f"任一报警 {counts['alarm']} 对，各项有重叠。首级缺少完整链才出现的人员风险 {counts['full_only_people_risk']} 对。"
        'D 场无逐帧人工真值，不能据此计算人物召回或从人进入视野到算法报警的时间。',
        '',
        '## D 场从驱动标时到输出',
        '',
        '单位 ms，每格为中位数 / P95。原速异步回放按归档主机收完 JPEG 的相对间隔投递。'
        '回放单调时钟平移到归档主机轴，合成后用于时延分解。物理采集时并未运行这条推理链。',
        '',
        '|环节|后摄 video0|前摄 video2|','|---|---:|---:|']
    fields = [('dq','V4L2 标时至板端出队后读钟'),('transit','出队至主机读完该路，估计'),
              ('host_age','标时至主机读完该路，估计'),('host_pair_age','标时至双路收齐，估计'),
              ('put_slip','回放计划到达到入队前读钟'),('queue','回放入队前读钟至开始解码'),
              ('decode','本地读盘、JPEG 解码及校验'),('infer_queue','双路解码齐至推理开始'),
              ('first_infer','推理开始至首级输出'),('full_infer','推理开始至完整结果及 GPU 同步'),
              ('first','标时至首级可用，估计'),('full','标时至完整可用，估计')]
    def cell(s):
        return f"{s['p50']:.2f} / {s['p95']:.2f}"
    for key,name in fields:
        rows.append('|'+name+'|'+ '|'.join(cell(cam[k][key+'_ms']) for k in ('video0','video2'))+'|')
    rows.extend(['',
        '源时间取 V4L2 单调钟，0x12001 含驱动声明的曝光起始位。实际曝光时刻、曝光时长、V4L2 缓冲入队、'
        '板端发送开始及其与 IMU 的绝对偏差无独立记录。板到主机采用既有两秒因果 IMU 窗口最小偏移估计，'
        '出队映射不晚于本路收完。单向网络延迟未知。约 100 ms 的出队差不能全部归给曝光。'
        '双路解码可与收包并行，表中累计项及两级输出有重叠，不能逐行相加。',
        '',
        '|同一输入的原速回放|完整推理中位 / P95|较老图龄中位 / P95|交付时有效对数|20 ms 有效拍占比|全程有效相位|',
        '|---|---:|---:|---:|---:|---:|'])
    for tag,title in [('replay','本次异步'),('serial','本次串行'),('archive','历史异步')]:
        v = data[tag]
        s = v['cameras']['video0']
        c = v['pairs']
        rows.append(f"|{title}|{cell(s['full_infer_ms'])}|{cell(s['full_age_ms'])}|{c['full_eligible']}/576|"
                    f"{c['full_tick_pct']:.3f}%|{c['full_continuous_phases']}/20|")
    rows.extend(['',
        f"另按逐帧独立重测的读盘解码和完整识别成本，重建一条解码队列与一条推理队列，"
        f"交付时有效 {counts['estimate_eligible']}/576。"
        '本次原速复跑限三核运行，主机同期有其他仿真负载。串行需等双路收到且上次推理完成，'
        '异步可提前解码。两次都按队列顺序处理，不跳过旧帧。不同次运行的成本受设备调度影响，'
        '不能解释为相机固有延迟，也不能把估算队列当实测。',
        '',
        '沿用较老图龄含时钟采样余量 ≤250 ms，输出间隔 ≤250 ms，双路板时差 ≤10 ms。'
        'IMU、关节反馈、MIT 龄及上一板时间隔分别 ≤10、4、4 ms，上一主机间隔 ≤20 ms。'
        '4481 后摄关联 IMU 上一主机间隔约 27.10 ms，单独失效。'
        '在首个完整结果到最后一个结果之间，每 1 ms 检查最近一次交付是否仍有效，等权合并 20 个起始相位。',
        '',
        '## 既有横穿任务的条件推算',
        '',
        '32 图 400 项中，48 项空场，56 项未入区，32 项多次入区且首次入区前无对应停稳基线，'
        '三类均不填时限。其余 264 项有单次入区及对应候停。横穿速度是目标速度。下表的余量为每项代入 '
        '576 种延时后的中位数，再按组取中位数，单位 ms。负值表示晚于入区。',
        '',
        '|路线及横穿 m/s|项数|原组合及时|本次单视觉余量|历史单视觉余量|本次保留测距余量|',
        '|---|---:|---:|---:|---:|---:|'])
    for name,g in group.items():
        if name in ('prior','after'): continue
        title = name.replace('total','全部').replace('direct_','原探测 ').replace('wide_','扩大探测 ').replace('avoid_','绕行 ')
        rows.append(f"|{title}|{g['tasks']}|{g['original']}|{g['full']['rgb_medians']['p50']:.1f}|"
                    f"{g['archive']['rgb_medians']['p50']:.1f}|{g['full']['mixed_medians']['p50']:.1f}|")
    rows.extend(['',
        f"另按视觉帧是否受原测距触发后的轨迹影响分层。{group['prior']['tasks']} 项在原首次否决之前或同刻已得到这张图，"
        f"零延时仍及时 {group['prior']['zero']} 项，最好余量 {group['prior']['zero_best_ms']:.1f} ms。"
        f"另 {group['after']['tasks']} 项首次触发图在原否决之后，移除测距会改变后续观测，单视觉值只描述原轨迹。",
        '',
        f"单视觉最好的余量，本次 {full['rgb_best_ms']:.1f} ms，历史 {refs['rgb_best_ms']:.1f} ms，"
        f"本次首级 {tot['first']['rgb_best_ms']:.1f} ms。原组合中及时的 {tot['original']} 项均由测距触发。"
        f"固定原测距后，本次全部延时组合均及时的任务 {full['mixed_all']} 项。"
        '这些是纯时间预算，超龄也保留以展示积压，并不表示有效视觉覆盖。',
        '',
        f"每项 × 每对延时共 {tot['trials']} 个组合，重复使用同一组输入，不能视作独立试次。"
        f"进一步要求该图在决策拍仍有效，本次完整链有 {full['eligible']} 个有效组合，"
        f"其中仅视觉及时 {full['rgb_valid']}，组合及时且视觉有效 {full['mixed_valid']}。"
        f"历史异步相应为 {refs['eligible']}、{refs['rgb_valid']}、{refs['mixed_valid']}。"
        '交付后还要等待下一决策拍，期间可能再次过期。视觉无效时的测距独立余量见任务表，未评估自动恢复或放行。',
        '',
        '计算以合成标记首个实际报警帧的名义采样时刻为起点，前摄为 t，后摄为 t−4 ms。'
        '分别替换已有 80 或 84 ms，使用真实同侧标时至输出延时，向上取整到 20 ms 决策拍。'
        '组合取新视觉和既有测距的较早者。停稳成本取原首次否决至确认连续 500 ms 停稳的耗时，'
        '余量等于原首次入区时刻减去候选触发时刻及停稳成本。只替换首帧，不填失效帧，不另加一帧等待。',
        '',
        '这项诊断假设真实算法能在同一帧触发，路径、入区时刻及制动成本不变。'
        '真实人物并未出现在这些仿真图中，亦无真实测距与控制通信时延验证。'
        '没有将 V10 应用于红色标记，也没有重算改变报警后产生的轨迹。绝对曝光偏差与真实目标识别时机仍待独立测量。',
        '',
        '[逐帧时间](帧.csv) · [真实标签](标签.csv) · [400 项预算](任务.csv) · [参数和来源校验](核对.json)',
        ''])
    return '\n'.join(rows)
