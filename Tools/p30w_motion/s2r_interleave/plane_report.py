"""Report geometry, transfer and physical replay separately."""
import numpy as np

def rms(rows,k):
    return np.mean([v[k]**2 for v in rows])**.5

def report(dest,locks,compared,original,runs,stats,pairs,continuous):
    text=[]
    line=text.append
    line('# P30W 轮底高差与跨场转向')
    line('')
    line('**保留原机 URDF 衍生的 SR9。** 允许地面倾斜后，三次静止的轮底仍有 2.22–4.63 mm 高差。改变轮径或小腿参考角都能降低跨场静态残差，但两种改法都增大连续四次转向的航向误差。')
    line('')
    line('[原高差](原高差.csv) · [静止窗口](窗口.csv) · [标定参数](标定.csv) · [跨场误差](跨场.csv) · [锚点变更](锚点.csv) · [逐轴](逐轴.csv) · [整段](连续.csv) · [整段逐轴](连续逐轴.csv) · [来源](来源.json)')
    line('')
    line('## 平面能解释多少')
    line('')
    line('前次三个起点各取相同的 100 个静止反馈包。第一列沿 IMU 给出的竖直方向。第二列逐包拟合自由倾斜平面。第三列用同样的优化，改为只看胎面中线。表列逐包四轮高差的中位数。')
    line('')
    line('|静止前史|水平 mm|拟合平面 mm|仅中线 mm|法向偏离竖直 °|')
    line('|---|---:|---:|---:|---:|')
    for r in original:
        line(f"|{r['clip']}|{r['flat']:.3f}|{r['plane']:.3f}|{r['centre']:.3f}|{r['normal_deg']:.3f}|")
    line('')
    line('法向差可能混入地面倾斜、IMU 安装方向、关节偏置和轮胎接触变化。每个圆柱轮取圆心在法向上的投影，扣除半径乘轴线与法向夹角的正弦和半宽乘余弦绝对值。迭代更新接触边缘和四点的最小二乘平面。平面误差用于隔离几何因素，没有拿实测未来姿态驱动仿真。')
    line('')
    line('## 用另一场的数据检验')
    line('')
    line('旧版 98 个静止窗增加 C184 转向前与 D 转向后各 10 个。每窗 200 ms，按静止角速度、IMU、零速请求、状态字和 MIT 心跳筛查。按姿态平均，C 有 8 组，D 有 4 组。固定一个场次计算机身倾角偏置和随航向变化的地面分量。转到另一场时只保留机身偏置，用 D1_0 或 CL2_0 一次静止观测确定新地面分量。最后一列遍历同场所有不同的锚点与预测姿态组合。数值按法向微小旋转的二分量误差范数求 RMS。')
    line('')
    line('|拟合→检验|未作修正 °|仅机身 °|仅地面 °|二者结合 °|轮换锚点 °|')
    line('|---|---:|---:|---:|---:|---:|')
    for train,test in [('C','D'),('D','C')]:
        rows=[v for v in compared if v['side']==1 and v['train']==train and not v['used_as_anchor']]
        alternate=[v for v in pairs if v['side']==1 and v['train']==train]
        line(f'|{train}→{test}|'+'|'.join(f'{rms(rows,k):.3f}' for k in ('raw_deg','body_deg','floor_deg','both_deg'))+f'|{rms(alternate,"both_deg"):.3f}|')
    line('')
    line('分离平面后，四轮只剩一个独立高度对比量。用与平面坐标 x、y 和常数正交、绝对值之和为 1 的权重投影四个高度。只拟合左前和右后同号、右前和左后反号这一种模式。分别用法向半径投影和小腿角度导数拟合，在另一场重新计算精确几何和最优平面。下表沿用原轮宽。条件数为两种投影列各自归一后最大和最小奇异值之比。')
    line('')
    line('|拟合→检验|半径修正 mm|小腿参考 mrad|条件数|原对角 RMS mm|轮径后 mm|小腿后 mm|两者差 RMS mm|')
    line('|---|---:|---:|---:|---:|---:|---:|---:|')
    for r in locks:
        if r['side']!=1:continue
        subset=[v for v in compared if v['side']==1 and v['train']==r['train']]
        line(f"|{r['train']}→{subset[0]['session']}|{r['radius_mm']:.3f}|{r['calf_mrad']:.3f}|{r['condition']:.1f}|"+'|'.join(f'{rms(subset,k):.4f}' for k in ('diag_mm','radius_error','calf_error','corrected_diff'))+'|')
    line('')
    line('每个场次另以中线、原半宽的一半和完整轮缘比较，取 effort 或 MIT 推算的 PD 与中线或边缘雅可比反推静力，校验垂直力为正及摩擦余量。用“高度对比 = 等效轮径项 − 压缩系数 × 载荷对比”试算。')
    slopes=[r[k+'_k'] for r in locks for k in ('effort0','effort1','PD0','PD1')]
    line(f'压缩系数限制为 0 到 0.04 mm/N，属于敏感性假设。{slopes.count(0.)}/{len(slopes)} 种组合落在零下界。这一结果受刚体四轮同时触地、名义力矩和线性化限制，不能推断实胎没有压缩。')
    line('')
    line('## 能否改善运动')
    line('')
    line('每个起点仅用另一场、原轮宽下的两种修正。C184 使用 D，D7、D9 使用 C。半径假设只改变接触圆柱，质量与惯量保持不变。参考角假设只移动小腿 qpos0，仍在原始编码器坐标计算 PD。比较保持机身高度和保持最小轮底高度两种初态。实录 MIT 按板时输入，另一组让原厂 C05_v100 从仿真状态重新计算 MIT。各起点六条基准合计已对齐前版轨迹、目标、力矩和接触力指纹。')
    line('')
    line('共 30 条四秒轨迹。每格分母为三个起点各两种初态。要求腿位、四轮速度、后轮速度、倾角与相对航向的 RMSE 均低于本段原值，且倾角最大误差未超 15°。板时比对采用最近已生成的仿真状态。')
    line('')
    line('|上层目标|修正|前 0.4 秒改善|前 1 秒|前 2 秒|全 4 秒|4 秒中超 15°|')
    line('|---|---|---:|---:|---:|---:|---:|')
    for label,mode in [('实录 MIT','measured'),('自主策略','policy')]:
        for name,key in [('轮径','radius'),('小腿','calf')]:
            def match(q):return q['mode']==mode and q['change']==key
            hits=[sum(v['better'] for v in stats if match(v) and v['ms']==n) for n in (400,1000,2000,4000)]
            line(f'|{label}|{name}|'+'|'.join(str(v) for v in hits)+f'|{sum(v["first15_ms"] is not None for v in runs if match(v))}|')
    line('')
    line('[四秒试验](试验.csv) · [分窗](分窗.csv) · [百毫秒](百毫秒.csv)')
    line('')
    line('轮径修正使 D7、D9 自主策略的前两秒都改善。看到这一点后才追加 D12 连续 52.22 秒的四转检验，使用同一份 C 标定，保持机身起始高度。期间未重置仿真，未重新标定。D12 与前面的 D7、D9 重合。')
    line('')
    line('|几何|腿位 rad|四轮 rad/s|后轮 rad/s|陀螺 rad/s|倾角 °|航向 °|末端航向差 °|误差增大的轴数|')
    line('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    names=dict(base='原版',radius='轮径',calf='小腿')
    for r in continuous:
        if r['clip']=='D12':
            line(f"|{names[r['change']]}|"+'|'.join(f'{r[k]:.4f}' for k in ('leg','wheel','rear','gyro','tilt_deg','yaw_deg','end_deg'))+f"|{r['axes_worse']}|")
    line('')
    line('### 分方向检查')
    line('')
    line('各段以本段首样本为相对航向零点。数值为模拟转角减实录转角，单位度。单段不包含段间停顿，所以末端差不能直接相加。')
    line('')
    line('|动作|原版|轮径|小腿|')
    line('|---|---:|---:|---:|')
    for key in ('D7','D8','D9','D10'):
        line(f'|{key}|'+'|'.join(f'{r["end_deg"]:+.2f}' for r in continuous if r['clip']==key)+'|')
    line('')
    line('两次正向偏差都缩小，两次反向偏差都扩大，D10 两个候选均有 15/16 个轴退化。应先检查换向后轮速与机身角速度的残差，补独立轮心高度、轮载、参考平面和编码器零位，暂不修改模型。')
    line('')
    line('同一台 P30W-C0-HW0D3，原机 URDF，步长 0.5 ms，沿用四髋 4 ms、其他轴 0 ms 的模型假设。各轴时延未单独核验。全部使用历史开发记录，C、D 交换拟合和检验不构成未见场次。未连接实机或更换权重。从工作树根运行 `bash unit_tests/task_p30w_s2r_interleave/plane/replay.sh verify` 重建。')
    (dest/'报告.md').write_text('\n'.join(text)+'\n')
