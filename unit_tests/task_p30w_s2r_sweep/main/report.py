"""Turn verified mission receipts into an offline experiment report."""
from pathlib import Path
from collections import Counter
from statistics import mean,median
from s2r_sweep.verdict import read,require
from s2r_sweep.study import HERE as h
g=read(h/'汇总/分组.csv')
p=read(h/'汇总/配对.csv')
routes=read(h/'汇总/路线.csv')
jobs=read(h/'宽带核验/任务.csv')
entry=read(h/'宽带核验/入区.csv')
standard=read(h/'原带核验/任务.csv')
def count(rows,key):return sum(int(r[key]) for r in rows)
def avg(k):return mean(float(r[k]) for r in p)
def value(group,phase,speed='any',cohort='all'):
    r,=[r for r in g if (r['plan'],r['phase'],r['speed'],r['cohort'])==(group,phase,speed,cohort)]
    return r
a,b,c,d=value('standard','empty'),value('buffer','empty'),value('buffer','lane'),value('buffer','unmarked')
e=value('buffer','all')
counts=Counter(r['decision'] for r in routes)
bad=Counter(r['reason'] for r in jobs+standard if r['strict']!='1')
ne=Counter(r['provider'] for r in jobs+standard)
def span(x):
    a=[float(r[x]) for r in jobs if r['phase']=='unmarked' and r[x]]
    return f'{min(a):g} 至 {max(a):g}' if a else '无读数'
def show(z):return '、'.join(f'{k} {v} 项' for k,v in sorted(z.items())) or '无'
stops=[r for r in jobs if r['phase']=='unmarked']
late=[float(r['stable_margin_ms']) for r in stops if r['stable_margin_ms']]
bad_routes='、'.join(r['site'] for r in routes if r['decision']!='UNMARKED') or '无'
require(len(stops)==64 and all(float(r['appearance_ms'])==float(r['entry_ms']) for r in stops),'entry')
def after(k):
    a=[float(r[k])-float(r['appearance_ms']) for r in stops]
    return f'{min(a):g}–{max(a):g} ms，中位 {median(a):g} ms'
require(len(entry)==128 and all(int(r['still'])==int(r['event'])-1 for r in entry),'first and second')
parts=[]
for plan,title,phase,speed in [('standard','原带空场','empty','any'),('buffer','宽带空场','empty','any'),
        ('buffer','通道 0.8 m/s','lane','0.8'),('buffer','通道 1.25 m/s','lane','1.25'),
        ('buffer','路上突现','unmarked','any')]:
    r=value(plan,phase,speed)
    parts.append('|'.join(['',title,*[r[k] for k in ('runs','returned','swept','docked','entered','still','overlap','chosen')],'']))
rows=chr(10).join(parts)
f=value('buffer','all',cohort='development')
i=value('buffer','all',cohort='islands')
out=f"""# P30W-C0-HW0D3 从起点到返航的巡检验证

**{count(routes,'approved')}/32 条路线通过全部七项。** 预约巡检先读[逐图判定](汇总/路线.csv)。固定通道横穿 {c['chosen']}/128 项符合全部单次要求，临时出现在首段的目标为 {d['chosen']}/64。完整路线的首个未通过环节为 {show(counts)}。未走到突现判定这一步就已经不合格的图为 {bad_routes}。仅在本地仿真中核对任务提案，未接入真实设备及线上大模型。

## 规划路线与实跑

[地图](地图/布局.csv)有两组各 16 个新布局，共 8 个已有行业类别。S601–616 单侧隔墙，S617–632 外置巡检岛，使用相同的预定算法。每图做一次原规划带空场，扩大规划带做七次。目标从 y=3.6 或 7.6 m 一端在 4.60 s 出现，沿 x=4.6 m 穿过 4 m 通道。另两次沿去程首段前方 1.4 m 临时横穿，两端各一组。每组可多次入区。下表速度属于横穿目标。三站的模拟取证画面和完整返航分别检查。

|条件|任务数|完整返航|与整条线始终分离|终点位姿合格|有入区|入区前已停稳|许可重叠|整项通过|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

表内均按任务计。每次入区前必须已连续停稳 500 ms，指令为零，图调度与执行端均撤销运动许可。恢复至少等待净空 2 s。目标没进入预警区时，单独记为绕开，不计作制动成功。全程用 20 ms 位姿间线性插值和最短航向差，连续核对前向 −0.40 至 1.90 m、左右 0.84 m 的预警区与整条固定线，考虑坐标四舍五入，难判的相切算未分离。机身中心距固定占地和边界最少 0.67 m，回到起点误差 ≤80 mm 且方向误差 ≤5°。动态接触窗按 0.5 ms 核对。模型外的滑移和感知时延仍需独立实测。

[配对结果](汇总/配对.csv)显示，宽带平均多规划 {avg('plan_extra_m'):.2f} m，实际模拟轨迹平均相差 {avg('actual_extra_m'):+.2f} m，用时差中位数 {median(float(x['extra_ms']) for x in p)/1000:+.1f} s，包含中止试次。原带也有 {a['swept']}/32 条实际轨迹通过整条线分离检查，不能把全部改善归因于加宽。旧图的 [16 条可绕行轨迹](../envelope/正式/结论.md)都曾在起步扫过通道，起点与地图一起改变，跨版本差异仅供诊断。

宽带分组为单侧隔墙 {f['chosen']}/112，外置巡检岛 {i['chosen']}/112。执行端许可与目标入区重叠的突现任务有 {d['overlap']} 项，累计重叠时长范围为 {span('overlap_ms')} ms，调度层重叠 {d['graph']} 项。发生几何相交 {d['intersect']} 项。[入区事件](宽带核验/入区.csv)共 {len(entry)} 次，其中 {count(entry,'still')} 次提前停稳。64 次初次入区均未提前停稳，64 次再入区均已停稳。两次入区发生在同一个任务，不能重复算成功次数。

**突现的关键是出现时刻。** [64 项记录](宽带核验/任务.csv)中，出现时刻和首次入区时刻全部相等。相对出现时刻，执行端撤销许可用时 {after('deny_ms')}，速度指令归零 {after('zero_ms')}，达到连续停稳标准 {after('stable_ms')}。首个视觉告警为 {after('vision_ms')}。因为撤权在入区之后，原字段 stable_margin_ms 留空，不能填成零。这个用例没有给反应式制动留出提前量，下一步须将有预见距离的横穿与区内瞬现分开测。保持现有判定标准，不能将预设的出现时刻作为策略输入。

256 次仿真共签收 {count(jobs+standard,'signed')}/768 站。未完整返航原因有 {show(bad)}。宽带 S620 七次都未正常返回，S617 与 S629 各有一次固定通道试验未返回。原带 S604 在返航途中出现 geometry_outside_arrival，已签收 3 站，末端距起点 4.565 m，保留失败。两种离线提案分配为 {show(ne)}，环境由既定编号分配，不能据此比较两种大模型性能。详见[调度回执](汇总/调度.csv)与[分组统计](汇总/分组.csv)。

## 同机实测与仿真的距离

仅使用 C 场四段慢转、D 场两段长转历史记录，均已参与开发。按[时钟核验](../clock/正式/切换时钟与轨迹.md)，用动作前的心跳相位预测，5,945 个目标变化能在 4 ms 内对上策略发布，16 个起停切换最大偏差约 1.002 ms。只核实发布时间。C 场航向轨迹 RMSE 仍有 1.84–8.39°，其中 CL2 从 6.64 增至 6.85°。没有据此调整机械延迟或推断 IMU 的绝对延迟。

[驱动对照](驱动/积分.csv)每 0.5 ms 选最近已到指令，机身自由积分。原 SR9 生成指令逐点复现 6/6，机身倾角最高 2.05°。只替换实测腿、只替换实测轮、替换全部、替换全部并增加 0.25 N·m 轮轴阻力，分别有 2、5、3、3 段越过 45°。只替换一部分的实验打断了原来的反馈关系，只用于诊断。积分表的 valid 表示无积分告警、数值有限且倾角小于 45°，不能作为稳定性验收。保留每段轨迹和[可评分时间窗](驱动/比较.csv)。

[初态对齐](../seeded/正式/初态与自由积分.md)只在起点代入已知腿位、全轴速度、重力和陀螺，随后完全自由运行。全部实测 MIT 的 6 段仍全部超过 5°，2 段超过 45°。0.2 至 1 s 最差腿位 RMSE 中位数由 0.0545 降至 0.0396 rad，航向 RMSE 中位数由 0.843 增至 1.188°。未知接触载荷和初始离地量仍限制解释。没有采用新的动力学参数。

[真实双摄复测](../eyes/正式/结论.md)核对 5,374 帧，96 张历史主集人物框召回 73/82，低于 95%。同一组输入的异步图龄中位数在历史和并发复测中分别为 213.09 与 1,087.60 ms。另对上批固定轨迹做视觉触发时限估算，264 项即使零传输与推理延迟也至少差 29 ms。真实识别和本批合成站牌、合成目标是不同测试。

## 复现范围

先前 32 份开发回执发现新起点纵向坐标未换算，已隔离并修正再跑。宽带重跑期间进程退出，保留 106 份完成回执和不完整片段，原配置续算 118 次。汇总只计最终唯一的 256 次。首次偏差与中断残片只留工作树。32 图共用策略、传感器与部分首段条件，不当作 32 次独立现场验证。真实巡检仍待独立双场次、同步外部位姿和轮地接触、双摄曝光及线上调度验证。没有实机下发。
"""
with (h/'真实对照与转向.md').open('x') as stream:stream.write(out)
