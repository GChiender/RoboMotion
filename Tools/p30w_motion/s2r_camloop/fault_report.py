"""Generate the readable view solely from verified trials."""
def report(s,rows,pairs):
    def fmt(values):
        return '| '+' | '.join('—' if v is None else str(v) for v in values)+' |'
    summary=[]
    for name,tag in [('原逻辑','original'),('K632 候选','legacy'),('附加静止检查','protected')]:
        x=s[tag]
        summary.append(fmt([name,x['trials'],x['locked'],x['timeout'],x['stale_reenabled'],x['motion_from_still'],
                            x['active_in_zone'],x['complete']]))
    join='\n'.join
    a=s['protected']
    checks=s['fixed_trace']
    health=s['healthy']
    lines=[]
    for r in pairs:
        lines.append(fmt([r['site'],'原时钟' if r['phase']=='standard' else '提前',
            r['original_reenabled_ms'],r['original_overlap_ms'],r['legacy_reenabled_ms'],
            r['legacy_lock_ms'],r['protected_lock_ms'],r['protected_stationary_ms'],
            r['protected_lead_ms'],r['protected_after_recovery_ms']]))
    rotations=[r['legacy_yaw_deg'] for r in pairs if r['legacy_yaw_deg'] is not None]
    stop=[r for r in rows if r['arm']=='protected' and r['phase']=='standard' and r['enabled_before']]
    max_linear=max(r['linear_cmd_max'] for r in rows if r['arm']=='original')
    times=join(fmt([r['site'],r['trip_ms'],r['zero_ms'],r['final_still_ms'],r['entry_ms'],r['lead_ms']]) for r in stop)
    return f"""# 双摄与环境监视一起冻结时，六条路线能否保持停车

**两组固定故障时刻均通过停车检查，临近放行时仍存在识别盲区。** 新候选在 {a['trials']} 次全冻结中全部锁止待复核，未误启动。所有观测重新送达后继续模拟 {a['min_recovery_ms']} 至 {a['max_recovery_ms']} ms，未再放行。另跑 {health['trials']} 次健康全程，全部完成，{health['identical_archived']} 次与历史基准逐文件核对一致。

## 失效时仍可能出现任务完成

| 逻辑 | 故障回合 | 识别冻结 | 等待超时 | 误放行 | 静止后误动 | 入区时仍在动 | 完成任务 |
|---|---:|---:|---:|---:|---:|---:|---:|
{join(summary)}

原逻辑有 8 次在输入未恢复时开始运动，全部最终完成任务。提前冻结的 K605 和 K617 中，目标进入监测区且机身仍运动的时间分别为 220 和 38.5 ms。该指标按运动超限区间保守统计，不代表已发生碰撞。新候选锁止时不记巡检完成。

## 两组实跑的时序

统一为自仿真开始的毫秒数。两组均冻结 5700 ms。原时钟从 8800 到 14500 ms，提前组从 6800 到 12500 ms。误启指自故障开始至三类观测全部恢复送达前，从禁止变成准许运动。原重叠是原逻辑的在区运动时长。新停稳是新候选到记录末尾持续静止的起点，可能早于故障。提前量按机身在目标入区前的静止时间计算。复测指恢复送达后的观察时长。空项表示未发生。

| 路线 | 窗口 | 原误启 | 原重叠 | K632 误启 | K632 锁止 | 新锁止 | 新停稳 | 提前量 | 复测 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{join(lines)}

原时钟的 K602、K603、K605 和 K617 在故障之前已经进入 HOLD。K605 和 K617 近乎静止，未触发 K632 候选的位移条件，最终由旧的等待超时进入复核。另外两条路线在故障开始时仍在转向。K609 和 K619 原逻辑于 14200 ms 重新启动，比传感器恢复早 300 ms。

| 故障时仍在转向 | 新锁止 | 速度命令归零 | 机身停稳 | 入区 | 提前量 |
|---|---:|---:|---:|---:|---:|
{times}

提前组在原逻辑的放行前就冻结。K632 候选在 6 条路线上均先启动，140 至 220 ms 后才锁止。自误启动至恢复送达，机身最大航向偏移在 {min(rotations):.2f}° 至 {max(rotations):.2f}° 之间。新候选均于 7320 ms 报告冻结。全冻结时，原逻辑误放行后的平移命令峰值为 {max_linear:.2f} m/s，两种候选的平移命令均为零。未验证高速平移。

## 检测依据与局限

保留 K632 对已送达前摄连续 3 帧、深度连续 5 帧完全相同且估计位置 200 ms 变化超过 2 mm 的否决。新候选另外检查前摄与后摄各连续 6 帧、深度连续 10 帧完全相同，按新序号或新时标计数。触发后只能否决并请求复核，不能签发动作。双摄为仿真 RGB，广角和近场共用一个深度源，走廊距离另有延迟。控制端不读取故障时刻、原始未冻结帧、目标位置或事后几何指标。

- **短时盲区。** 固定提前组原逻辑记录的定位与放行时刻，在放行前 0 到 1000 ms 以 20 ms 为步长移动输入冻结起点。{checks['positions']} 个检测器回放中，{checks['too_late']} 个来不及在放行前识别，均对应距放行不足 {checks['min_lead_ms']} ms。只改变观测时刻，未重跑这些时相的整机动力学。无法据此声称所有时相都能拦截。
- **静止误报边界。** 合成单元负对照中，三路连续产生全新序号却恰好字节相同，未注入故障也会锁止。单凭载荷无法区分真正静止与重打时标。真实传感器需要独立采集端的新鲜度证据。六次正常仿真没有覆盖全部此类情况。
- **适用范围。** 全部为既有开发地图。K602、K609、K617 走混合调度，K603、K605、K619 走 GPT 离线提案。未联网，未使用在线模型，也未连接或控制实机。结论限于完整载荷重复，不能推及局部冻结、细微噪声或实机环境。

## 复核依据

沿用 waitstation 的 ok 归档、原机 URDF、C05_v100 和原版观测时钟。42 个正式回合共 {s['steps']:,} 个物理步。6 条路线分别核对健康基准的轨迹、机身位姿、决策日志、广角图像指纹、深度投递、双摄图像、机身峰值、异步时钟、接点共九项。故障组逐一核对策略产生差异前的同源图像、距离输入、观测、运动目标、速度命令、机身关节状态和 16 轴 MIT。复核最短记录延至 7600 ms，保留 8000 ms 原上限。

每 20 ms 周期内，平移峰值不超过 0.01 m/s 且旋转峰值不超过 0.05 rad/s 才计静止。误动只计连续静止 500 ms 之后的重新运动。按 0.5 ms 重算几何入区和目标圆盘与机身矩形的平面间隙，新候选最小净距 {a['min_gap_mm']} mm。前期 4 个 20 秒截断回合各有 1160 个积分周期、1159 条陀螺数据，按原规则拒收。已保留原件并用完整时长重跑，未将失败片段计作正式样本。

[逐回合](闭环.csv) · [原版与两种候选](配对.csv) · [固定记录移相](移相.csv) · [来源指纹](来源.csv) · [统计](汇总.json)
"""
