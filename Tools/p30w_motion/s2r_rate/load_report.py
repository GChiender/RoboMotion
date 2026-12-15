"""Human-readable comparison built exclusively from the run under review."""
from .load import OFFSETS

def report(dest,runs,stats,axes,static):
    text=[]
    line=text.append
    index={(q['clip'],q['mode'],q['offset_mm'],q['ms']):q for q in stats}
    trial={(q['clip'],q['mode'],q['offset_mm']):q for q in runs}
    clips=('C184','D7','D9')
    def cell(k,mm,ms=2000,mode='measured'):
        return index[k,mode,mm,ms]
    def count(mode,ms):
        return sum(r['better'] for r in stats if r['ms']==ms and r['mode']==mode and r['offset_mm'])
    line('# P30W 转向失配与前后配重')
    line('')
    line('**保留原机 SR9。** 平移机身惯性中心可以改变后轮占载，有时能显著延后大幅偏离。但在三个起点、八种非零偏移中，'+
         f'仅 {count("measured",2000)}/24 组实录 MIT 回放在首两秒同时改善倾角、相对航向、腿位、四轮和后轮速度。')
    line('')
    line('[分窗](分窗.csv) · [逐轴](逐轴.csv) · [百毫秒](百毫秒.csv) · [首次事件及轨迹指纹](试验.csv) · [静力反算](静力.csv) · [数据和版本](来源.json)')
    line('')
    line('## 同一段实录 MIT')
    line('')
    line('每段的首两秒内均未触发 15° 标记，下面使用这段共同窗口。后轮占载是两后轮承担的垂向冲量在四轮中的占比，来自仿真。倾角为重力方向夹角。航向为分别从各自首个 IMU 样本起算的变化量之差。误差列均为 RMSE。最后一列查满四秒，横线表示未越过。')
    line('')
    line('|起点|机身偏移 mm|整机偏移 mm|后轮占载|倾角 °|航向 °|腿位 rad|轮速 rad/s|后轮 rad/s|首超 15° s|')
    line('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in clips:
        for mm in sorted(OFFSETS):
            r=cell(k,mm)
            hit=trial[k,'measured',mm]['first15_ms']
            when='—' if hit is None else f'{hit/1000:.3f}'
            line(f"|{k}|{mm:+d}|{r['whole_mm']:+.2f}|{r['rear_share']:.2%}|{r['tilt_deg']:.3f}|{r['yaw_deg']:.3f}|{r['leg']:.4f}|{r['wheel']:.4f}|{r['rear']:.4f}|{when}|")
    line('')
    base,alt=cell('D7',0),cell('D7',-30)
    line(f"- D7 后移 30 mm 后，后轮占载增加 {(alt['rear_share']-base['rear_share'])*100:.2f} 个百分点。倾角 RMSE 下降 {1-alt['tilt_deg']/base['tilt_deg']:.1%}，但航向从 {base['yaw_deg']:.2f}° 变为 {alt['yaw_deg']:.2f}°。C184 同方向的后轮误差从 {cell('C184',0)['rear']:.3f} 增至 {cell('C184',-30)['rear']:.3f} rad/s。")
    base,alt=cell('D9',0,4000),cell('D9',-20,4000)
    line(f"- D9 后移 20 mm 后，四秒倾角峰值从 {base['peak']:.2f}° 降至 {alt['peak']:.2f}°，航向 RMSE 从 {base['yaw_deg']:.2f}° 增至 {alt['yaw_deg']:.2f}°。原版末段已失配，四秒数字仅描述差异。后移 30 mm 时峰值回升至 {cell('D9',-30,4000)['peak']:.2f}°。")
    line('- 不能把机身随时钟偏离实录后继续执行相同的上层目标，等同于实机在同一环境中的自主控制。下层 PD 均读取当前仿真状态。')
    line('')
    line('## 自主反馈和固定目标')
    line('')
    line('同样的上层速度命令和初态下，policy 用原厂 C05_v100 从仿真状态重新计算目标。locked 固定原版策略产生的整段 MIT，measured 采用板端实录。前两者在偏移为零时共用一条基准。下表每格分母是三段各八档，共 24。前四列要求对应窗口五项 RMSE 均严格低于基准，且倾角峰值不超过 15°。末列单独列出四秒内超 15° 的次数。')
    line('')
    line('|输入|0.4 秒改善|1 秒改善|2 秒改善|4 秒改善|4 秒越界|')
    line('|---|---:|---:|---:|---:|---:|')
    for name in ('measured','locked','policy'):
        bad=sum(r['first15_ms'] is not None for r in runs if r['mode']==name and r['offset_mm'])
        line('|'+name+'|'+'|'.join(str(count(name,h)) for h in (400,1000,2000,4000))+f'|{bad}|')
    line('')
    line('### 各轴代价')
    line('')
    line('同样是首两秒，取 D7 有明显倾角变化的 −30 mm，在三个起点原样复查。每格按原版 → 后移列出实录 MIT 下的误差。前十二轴用位置 rad，后四轴用速度 rad/s。')
    line('')
    line('|轴|C184|D7|D9|')
    line('|---|---:|---:|---:|')
    positions={(r['axis'],r['clip'],r['offset_mm']):r['rmse'] for r in axes if r['ms']==2000 and r['mode']=='measured'}
    for axis in dict.fromkeys(r['axis'] for r in axes):
        line('|'+axis.replace('_joint','')+'|'+'|'.join(f'{positions[axis,k,0]:.4f} → {positions[axis,k,-30]:.4f}' for k in clips)+'|')
    line('')
    line('## 由静止前史反算')
    line('')
    line('这项诊断在看到转向结果后追加。每段取 100 个反馈时刻，C184 与 D7 取起点前 2.8–2.6 秒，D9 取前 1.2–1.0 秒。三段速度请求均为零，关节速度与陀螺各轴小于 0.05 rad/s。IMU 插值仅用于静态几何。')
    line('')
    line('设四轮同时支撑，忽略加速度和速度项。给定反馈姿态和腿位，以接触雅可比的转置把接触力映射为广义力，精确平衡浮动基座六个分量，使关节力矩残差的平方和最小。分别比较轮胎中线和最低边缘接触、effort 名义回读和 MIT 推算的限幅 PD。正值为前移。')
    line('')
    line('|起点|胎面|力矩来源|最低残差对应 mm|原残差 N·m|最低残差 N·m|轮底高差中位 mm|')
    line('|---|---|---|---:|---:|---:|---:|')
    for r in static:
        if r['best']:
            loc='中线' if r['contact']=='centre' else '边缘'
            line(f"|{r['clip']}|{loc}|{r['torque']}|{r['offset_mm']:+}|{r['base']:.4f}|{r['error']:.4f}|{r['spread_med']:.2f}|")
    line('')
    line('静态残差最小的位置在 C184 偏前，在 D9 偏后。轮底高差不随质心移动而改变，四轮刚性同时接地的假设与平面几何不相容。缺少逐轮称重和独立轮胎变形量，且 effort 未经外部力矩校准。下一项优先检查站稳时的安装零位、地面法线和四轮接地高度，暂不把任何偏移写入模型。')
    line('')
    line('## 复核条件')
    line('')
    line('P30W-C0-HW0D3，原机 URDF 衍生 SR9。机身 21.749 kg，整机 57.270 kg。只沿 base_link 的 x 轴平移机身质心，惯量关于自身质心保持不变，质量、摩擦和其他参数不变。非零偏移时调用 mj_setConst 重算偏移后的常量，在起始姿态的机身坐标系中校验整机位移。该范围仅作灵敏度诊断。')
    line('')
    line('78 条四秒轨迹各 8000 步，共 624000 步。板端 MIT 经心跳及时间检查后按四髋 4 ms、其他轴 0 ms 上次值保持，延迟沿用模型假设。以实测关节和 IMU 的板端时标读取最近的已生成模拟状态，最大样本年龄 0.5 ms。每个起点 2000 条关节和 800 条 IMU 观测。前版三条策略基准及 D7 实录回放的轨迹、指令指纹通过。每步地面法向合力与基座约束力垂向分量核对。')
    line('')
    line('C184 取自 C 场。D7、D9 是同一 D 场的两个起点。全为开发记录。静止窗口、仿真和前版回归不能替代独立场次验证。仅离线，无设备连接，未更新权重。工作树根目录运行 `bash unit_tests/task_p30w_s2r_rate/load/replay.sh verify` 校验并重新计算。')
    (dest/'报告.md').write_text('\n'.join(text)+'\n')
