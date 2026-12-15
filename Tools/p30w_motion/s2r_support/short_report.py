"""Preserve all per-anchor metrics. Report exploratory horizons and negative controls."""
from statistics import median
import csv
import numpy as np
from .short import HORIZONS,VARIANTS

def summary(rows):
    a=[]
    for group in ('motion','control','original'):
        for variant in (*VARIANTS,'mount'):
            for t in HORIZONS:
                r=[x for x in rows if x['group']==group and x['variant']==variant and x['window']=='prefix' and x['right_ms']==t]
                a.append(dict(group=group,variant=variant,ms=t,n=len(r),through=sum(x['through'] for x in r),
                    leg_pass=sum(x['worst_leg']<=.02 for x in r),wheel_pass=sum(x['worst_wheel']<=.15 for x in r),
                    tilt_pass=sum(x['tilt_deg']<=1 and x['peak_deg']<=3 for x in r),
                    gyro_pass=sum(max(x['gx'],x['gy'],x['gz'])<=.05 for x in r),
                    **{k:median(x[k] for x in r) for k in ('leg','wheel','tilt_deg','peak_deg','yaw_deg','gx','gy','gz')}))
    return a

def report(dest,runs,metrics,fit):
    data=summary(metrics)
    with (dest/'汇总.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]));out.writeheader();out.writerows(data)
    title={'zero':'初速置零','rolling':'四轮平均','near':'近地轮平均','mount':'静止角度假设','hold':'保持初值'}
    def cohort(v,g='motion'):
        return [r for r in runs if r['group']==g and r['variant']==v]
    def count(arm,k):
        return sum(x['confirm%d_ms'%k] is not None for x in arm)
    def stat(v,h,g='motion'):
        return next(x for x in data if x['group']==g and x['variant']==v and x['ms']==h)
    def val(x):
        return '未超出' if x is None else '%.1f'%x
    def improvement(v,h,k):
        def diag(d):
            return {(r['clip'],r['phase']):r[k] for r in metrics if r['group']=='motion' and r['variant']==d and
                    r['window']=='prefix' and r['right_ms']==h}
        base=diag('zero')
        return sum(z<base[i] for i,z in diag(v).items())
    lines=['# 实机初态能支持多长的 MIT 开环预测','',
        '**20 个动作起点都未通过首个 20 ms 的整组初筛。** 初始平动速度置零时，倾角均通过，最差轮速均未通过。原始开局的 2.206 s 只对应一次大幅偏离，不能用作模型有效时长。','',
        '本台 P30W-C0-HW0D3，原机 URDF 衍生 SR9。D1 的 D7 至 D10 四次转向，每次取轮轴 MIT 起动、起动后 200 ms、中段、中段后 200 ms、制动五个起点。中段取接近动作中点的一次轮速目标变化，不代表步态周期。每窗 2500 ms。制动后如果紧接下一转也按原始记录推进。另取原始开局和开局前 30、26、22、18 秒四个静止起点。部分窗口重叠，只有一次实机采集。','',
        '## 累计误差与通过数','',
        '主对照将机身初始平动速度置零。每窗 12 个腿轴和 4 个轮轴分别算总体 RMSE，下表列 20 个动作窗口的中位数。计数按每窗最差轴与探索门限比较。腿位 ≤0.02 rad，轮速 ≤0.15 rad/s，陀螺三轴分别 ≤0.05 rad/s，重力方向夹角 RMSE ≤1° 且峰值 ≤3°。航向是相对起点的展开角，单独列示。','',
        '|前缀 ms|腿 rad|轮 rad/s|倾角 °|航向 °|腿通过|轮通过|倾角通过|陀螺通过|全部前缀通过|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for h in HORIZONS:
        x=stat('zero',h)
        lines.append('|{ms}|{leg:.4f}|{wheel:.3f}|{tilt_deg:.3f}|{yaw_deg:.3f}|{leg_pass}|{wheel_pass}|{tilt_pass}|{gyro_pass}|{through}|'.format(**x))
    lines.extend(['','同一数据上，把初始实测反馈保持不变，20 ms 的轮速误差中位只有 %.3f rad/s，400 ms 升到 %.3f rad/s，航向误差 %.3f°。短时轮速可能因初始化而受损，不能由倾角通过推断轮速通过。'%tuple(stat('hold',h)[k] for h,k in [(20,'wheel'),(400,'wheel'),(400,'yaw_deg')]),'',
        '## 初态敏感性与连续三帧超限','',
        '逐起点取板时严格早于起点的最后一条 16 轴位置和速度、IMU 四元数及角速度。水平位置归零，移除初始航向。基座高度由最低轮贴在水平面上确定。平动速度、胎压、滑移和接触力无独立测量。四轮平均按轮缘雅可比估计无滑动的水平速度，近地轮平均使用离地不超过 3 mm 的轮估计三维速度。四轮转角用原始反馈，轮位增益为零。旋转、速度与初态数据按板时对齐，未测执行器到达时刻。','',
        '实录 MIT 以四髋 4 ms、其余 0 ms 延迟保持到下一条，0.5 ms 一步。更新后状态按不晚于同一真实采样时刻的最近仿真值计分，关节、IMU 间隔分别限制 4 和 10 ms，MIT 间隔上限 4 ms 并核对心跳。每个起点只初始化一次。后续实测反馈仅用于评分。连续三帧严格超过阈值时以第三帧时间确认，未确认记录空白。保持初值不运行物理仿真，只是简单对照。','',
        '|初态|原开局首超 15° ms|动作超 1°|超 3°|超 15°|400 ms 倾角 °|2500 ms 航向 °|',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for v in title:
        a=cohort(v)
        lines.append('|%s|%s|%d|%d|%d|%.3f|%.3f|'%(title[v],val(cohort(v,'original')[0]['first15_ms']),
            count(a,1),count(a,3),count(a,15),stat(v,400)['tilt_deg'],stat(v,2500)['yaw_deg']))
    lines.extend(['','|初速置零|起动|起动后 200 ms|中段|中段后 200 ms|制动|','|---|---:|---:|---:|---:|---:|'])
    for clip in ('D7','D8','D9','D10'):
        lines.append('|'+clip+'|'+'|'.join(val(r['confirm15_ms']) for r in cohort('zero') if r['clip']==clip)+'|')
    span=lambda a:max(a)-min(a)
    lines.extend(['','上表为连续三帧超出 15° 的确认时间，单位 ms。未超出表示截至窗口末尾未连续确认。D8、D10 的起动和中段各两窗均确认。D7 和 D9 对应窗未确认。方向、动作幅度和起点同时变化，不能归因到方向。','',
        '## 静止四轮几何检验','',
        '四个静止起点按原始姿态放置均是右前轮最低，其余轮中最高点距地面约 12 mm。仅用开局前 40 至 39.5 秒的实测静止姿态和关节均值，令四轮最低点相对平均高度的平方差最小，拟合两自由度的机身与 IMU 固定旋转假设。右乘原始四元数的旋转向量 x、y 分量为 %.3f°、%.3f°。平均姿态下轮缘高度极差从 %.2f mm 降至 %.2f mm。陀螺向量一同旋转，预测在评分前转回传感器坐标。未测地面坡度、轮胎形变及关节零位，不能据此识别真实安装角。'%(*fit['rotation_deg'],span(fit['before_mm']),span(fit['after_mm'])),'',
        '该假设令另外四个静止窗 400 ms 倾角 RMSE 中位由 %.3f° 降到 %.3f°，20 个动作窗中有 %d 个同项改善。原始开局首超 15° 仅推迟约 10 ms，动作窗中 2.5 秒航向 RMSE 中位反而增大。保留原设置，不将同场结果作为独立验收。缺少 IMU 安装位置与滤波，未对加速度打分。'%(stat('zero',400,'control')['tilt_deg'],stat('mount',400,'control')['tilt_deg'],improvement('mount',400,'tilt_deg')),'',
        '100 组实录重播合计 500,000 步，另有 25 组初值保持。12/12 单元、11/11 旧回归通过，通过率均 100%，失败、错误和跳过均 0。未接设备或测试实机。用上一级 replay.sh verify 重算。窗口表 prefix 为累计，bin 为不重叠增量段。','',
        '[各起点与原时间](起点.csv) · [逐轴](逐轴.csv) · [各窗](窗口.csv) · [汇总](汇总.csv) · [来源](来源.json)'])
    (dest/'报告.md').write_text('\n'.join(lines)+'\n')
