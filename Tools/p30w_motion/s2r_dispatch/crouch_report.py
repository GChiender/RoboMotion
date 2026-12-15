"""Audit and seal the offline experiment. No large trace rewriting on verification."""
from pathlib import Path
import sys,json
import numpy as np
from . import crouch as c,crouch_trial as t,crouch_effect as effect,crouch_real as real
from s2r_settle.park_score import table
from .crouch import need,sha


def recentered(r):
    return bool(r['long_stop'] and r['full_support'] and r['loop_mm']<=80 and abs(r['loop_yaw_deg'])<=5)


def put(file,raw):
    if file.is_file():need(file.read_bytes()==raw,'record changed '+file.name)
    else:
        with file.open('xb') as f:f.write(raw)


def get(file):return json.loads(file.read_text())


def unpack(row):
    return {k:v if isinstance(v,(int,float,str,bool)) or v is None else json.dumps(v,ensure_ascii=False)
            for k,v in row.items()}


def verify(base):
    plan=get(base/'设计.json')
    for key,root in [('code',c.ROOT),('historical',c.EXP)]:
        for p,h in plan[key].items():need(sha(root/p)==h,p)
    need(c.audit_reference()==plan['reference'],'record mismatch')
    trials=[]
    for row,scene in t.cases():
        tag='_'.join(row[k] for k in ('id','model','mode','brake'))
        r=get(base/'试次'/(tag+'.json'))
        need(r['loss_sha']==sha(c.PARK/r['loss_file']),'loss link')
        with np.load(base/'试次'/(tag+'.npz')) as a,np.load(c.PARK/r['loss_file']) as p:
            need(np.array_equal(a['standing'],p['state'][250:].astype('f4')),'reference clock')
            need(np.array_equal(a['align_pose'][0],a['d27_pose'][0]) and
                np.array_equal(a['standing'][0],a['align_pose'][0,:13]),'start position')
            for prefix,k in (('align','sit'),('d27','raw'),('stand','rise')):
                if not r[k]:continue
                state,time=a[prefix+'_pose'],a[prefix+'_ms']
                need(np.isfinite(state).all() and time[0]==0 and abs(time[-1]-r[k]['duration_ms'])<1.e-6,'duration')
                need(np.diff(time).max()<=20.00001 and np.diff(time).min()>0,'samples')
                need(not r[k]['old_gate'] and r[k]['screen'],'recorded boundaries')
            need(r['rise'] and np.array_equal(a['align_pose'][-1],a['stand_pose'][0]),'rise branch')
            initial=t.angles(a['align_pose'])[0]
            final=t.angles(a['stand_pose'])[-1]
            need(abs(final-initial-r['rise']['loop_yaw_deg'])<.0001,'yaw')
        trials.append(r)
    need(len(trials)==48,'count')
    measured=[];matched=[]
    for model in ('sr9','fit1'):
        w,_,ix=t.setup(t.cases()[0][1],model,'fixed')
        for name in c.REAL_IDS:
            stem=base/'实录核对'/(name+'_'+model)
            facts=get(stem.with_suffix('.json'))
            measured.extend(facts['results'])
            with np.load(stem.with_suffix('.npz')) as series:
                need(not facts['proof']['issues'],'raw source issues')
                tm=(int(series['origin'])-int(series['anchor']))+np.rint(series['sim_ms']*c.MS).astype('i8')
                clock=np.arange(0,5_000_000_001,20*c.MS,dtype='i8')
                q=real.interp(tm,series['sim_pose'].astype('f8'),clock)
                matched.append(dict(record=name,model=model,**effect.decompose(w,ix,q,clock)))
    need(len(measured)==20,'historical replay matrix')
    components=[]
    for p in sorted((base/'位移源').glob('P*.json')):
        rows=get(p)
        need([r['wheel_kd'] for r in rows]==[5.,0.,12.],'wheel columns')
        for r in rows:
            need(abs(r['shift_mm']-r['hub_mm']-r['fold_mm'])<1.e-7,'closure')
            components.append(r)
    need(len(components)==12,'interventions')
    observed=get(base/'位移源/实录几何.json')
    common=[]
    for r in observed:
        for s in [z for z in matched if z['record']==r['record']]:
            d={k:'real_'+k for k in r if k!='record'}
            full=dict(s,**{d[k]:r[k] for k in d})
            common.append(full)
    return plan,trials,measured,components,common


def describe(base,plan,trials,measured,components,common):
    def span(rows,k,precision=3):
        data=[r[k] for r in rows]
        return f'{min(data):.{precision}f}–{max(data):.{precision}f}'
    raw=[r['raw'] for r in trials]
    sit=[r['sit'] for r in trials]
    ride=[r['rise'] for r in trials]
    obs=[r for r in measured if r['phase']=='sit']
    direct=[r for r in obs if r['case']!='A2A3']
    A=[r for r in measured if r['case']=='A2A3']
    base5=[r for r in components if r['wheel_kd']==5]
    return_count=sum(recentered(row) for row in ride)
    report=f"""# 失联后坐下的离线边界

**保持故障挂起，不将自动坐下或自动恢复接入巡检。** 给定停稳后切换的假设，48 次仿真均由轮支撑过渡至腹底和大腿支撑。坐下时机身水平最大偏移 {span(sit,'max_xy_mm',1)} mm。原巡检保护边界通过 {sum(x['old_gate'] for x in sit)}/48。另开独立恢复分支，48 次都能重新四轮支撑，但仅 {return_count} 次满足相对起点 80 mm、5° 的姿态筛查，{sum(abs(x['loop_yaw_deg'])<=1 for x in ride)} 次达到 ±1°。真机没有独立平动测量，不能把模拟偏移当作现场位移。

## 原件与能够证明的行为

本机 P30W-C0-HW0D3 的主板存档包含 main.yaml、sit_down.yaml、stand.yaml，规则允许 locomotion 切到 sit_down，后者允许 stand。各动作线程周期 2 ms。有行走和站立网络，未找到可离线运行的原厂坐下执行程序。这里只重建位置参考，未写入硬件指令、部署接口、策略权重或板端状态机。

在坐下前取最近的实机反馈，使用原参数的两段目标和速度、加速度、加加速度上界。按各轴共用段时间、对称加加速度和中间匀速段计算。12 个腿轴均按名字映射，车轮位置不作反馈真值。以下时间差为解析完整轨迹时长减原记录动作边界，误差按共同样点计算。坐下分支按实录提前一个 2 ms 样点转被动阻尼。起身终点继续保持且没有使用同样的截断。

|原始记录|动作|初始腿刚度|实录拍数|时间差 ms|参考最大误差 rad|
|---|---|---:|---:|---:|---:|
"""
    for r in plan['reference']:
        report+=f"|{r['record']}|{r['part']}|{r['prior_kp']:.0f}|{r['observed']}|{r['ms_delta']}|{r['peak_rad']:.4g}|\n"
    report+="""
坐下参考可以重现，不代表车辆动力学也匹配。A2 接 A3 为同一场连续 17.850 s 的坐下、卸力、起身、保持，起身选用最近状态仍有量化级起点差，未按未来误差重新选帧。其余三条由腿刚度 80 切入坐下。四场均是历史回归，没有专门实测的失联坐下事件，也不是独立盲验。

## 用真机输入核查仿真

每条按原始 MIT 板时回放，0.5 ms 物理步在收到生效目标后更新，四髋有效延迟 4 ms，fit1 轮轴 5.5 ms。以动作前约 40 ms 的实测关节和最近 IMU 初始化自由基座，水平初速按零、机身高度由最低碰撞点估计。使用巡检同款地面与两套轮轴模型。误差在真实板端关节和 IMU 采样时刻插值统计。表内航向来自四元数首尾差，陀螺积分仅用于交叉核对，视作机身 z 轴积分。

|坐下原档|模型|真机航向 °|真机积分 °|仿真航向 °|仿真积分 °|最差腿位 rad|最差轮速 rad/s|最差陀螺 rad/s|重力方向 °|合格|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
"""
    for r in obs:
        report+=f"|{r['case']}|{r['model']}|{r['real_yaw_deg']:.3f}|{r['real_gyro_z_deg']:.3f}|{r['sim_yaw_deg']:.3f}|{r['sim_gyro_z_deg']:.3f}|{r['worst_leg_rad']:.4f}|{r['worst_wheel_rad_s']:.4f}|{r['worst_gyro_rad_s']:.4f}|{r['gravity_deg']:.3f}|{'是' if r['physical_pass'] else '否'}|\n"
    report+=f"""
沿用最大轴 RMSE 门槛，腿位 0.02 rad、轮速 0.15 rad/s、陀螺 0.05 rad/s，重力方向 RMSE 1°、峰值 3°。三条行走姿态坐下通过 {sum(x['physical_pass'] for x in direct)}/6。A2 接 A3 两个模型各四阶段，共 {sum(x['physical_pass'] for x in A)}/8 个阶段通过。C184 航向甚至反向，说明模拟航向误差不能按实机定量预测。回读力矩和仿真限幅后驱动力矩的差异仅列诊断，两者不等价。完整明细见 实录一致性.csv。列 peak_torque_error_nm 表示 16 轴中最大的单轴力矩 RMSE，不是瞬时误差。D27 卸力后约 461 ms 存在主机 IMU 收包间隔过长，实录核查止于卸力后 300 ms。

## 故障长停分支

选择常规 P01、平移 P08、航向 P10、滑速 P19、再动 P29 与 P46，组合 SR9 或 fit1、心跳超时或单次后摄缺帧、原制动 12 或 8→12，共 48 例。来自失联长停01，属于刻意挑选的压力回归。原始调度记录在故障后维持 REVIEW，分支前查连续 101 拍传感停稳和零请求、零速度命令、故障仍锁存，及至少 10 次调度无许可。仅在仿真审计中另查连续 25 拍平面速率不超过 10 mm/s、角速率不超过 0.05 rad/s 的停稳状态已持续 2 s。原场提前停稳又越线的反例保留。用原命令、原策略和零速保持复演至故障检出后 5 s。核对母档状态与初始 MIT 完全一致再分支。

**从这里开始只有 MuJoCo 物理演算。** 未让调度器批准坐下，未尝试继续任务。各分支分别保留站立长停、直接套入 D27 历史轨迹和由当前模拟反馈重建的轨迹。后者用相距约 2.5 ms 的前次模拟关节采样。原始轨迹只覆盖卸力后 300 ms，延长 5 s 仅用于起点对齐的候选，禁止比较不同长度的末帧作为收益。

|对照|起点最大腿差 rad|首 20 ms 腿峰值需求 N·m|最大水平偏移 mm|最大航向变化 °|
|---|---:|---:|---:|---:|
|直接套入 D27|{span(raw,'entry_rad',5)}|{span(raw,'entry_peak_nm',2)}|{span(raw,'max_xy_mm',2)}|{span(raw,'max_yaw_deg',2)}|
|按模拟反馈重建|{span(sit,'entry_rad',7)}|{span(sit,'entry_peak_nm',2)}|{span(sit,'max_xy_mm',2)}|{span(sit,'max_yaw_deg',2)}|

- 对齐后最早 {min(a['min_height_ms'] for a in sit):.1f} ms 机身低于原巡检的 0.25 m 高度线。腹底首次着地 {span(sit,'first_body_ms',1)} ms，随后大腿着地。最低高度 {span(sit,'low_z',4)} m。机身沿初始朝向净前移 {span(sit,'longitudinal_mm',1)} mm、横向偏移 {span(sit,'lateral_mm',1)} mm。同期不切姿态的长停对照从相同的分支点至原仿真结尾，最大水平变化 {span(trials,'hold_max_mm',2)} mm。
- 坐下时最大关节速度 {max(r['peak_rad_s'] for r in sit):.3f} rad/s，滚转或俯仰峰值 {max(r['peak_orientation_rad'] for r in sit):.4f} rad，驱动限幅 {sum(r['clip_steps'] for r in sit)} 个物理步。力矩采用物理与配置较小值，腿轴 150 N·m、轮轴 60 N·m。地面总法向力峰值 {span(sit,'peak_force_N',1)} N，最大穿深 {max(r['peak_depth_mm'] for r in sit):.3f} mm。这些检查不能证明接触冲击可接受。未取得轮载或腹底支撑力的实测真值，峰值为模型接触参数下的读数。
- 原巡检将低于 0.25 m 或非轮接地视作异常。保留该失败结论，仿真副本继续积分用于解释物理。独立的姿态筛查检查 YAML 姿态范围、关节速率、力矩、10 mm 穿深、无异常几何体碰撞和无完全离地。此筛查只允许继续离线分析。
- 48 例在坐下卸力 5 s 后满足姿态、2 s 连续停稳和腹底支撑筛查，随后单独假设执行 stand 并保持 5 s，未用失联事件授权起身。四轮末 2 s 均有支撑 {sum(r['full_support'] for r in ride)}/48。回到站姿后相对动作前水平残差 {span(ride,'loop_mm',2)} mm，航向残差 {span(ride,'loop_yaw_deg',2)}°，最差腿关节角相差 {span(ride,'loop_leg_rad',4)} rad。按 5° 回归筛查有 {len(ride)-return_count} 次不能恢复到点资格。起身进入位置站立，原始状态为行走策略的站立，关节目标本来就不同。没有验证返回行走策略的再切换。

## 为什么出现约 0.30 m 位移

额外对照只取 P01、P46 的心跳中断和 8→12 历史制动。保持同一个初态和腿参考，改变坐下段轮速阻尼，机械阻尼不改。下表截止首次非轮接地，沿机头初始方向取投影，单位 mm。机身前移等于四轮中心的平均前移加四轮中心相对机身的平均后收，前者与后者分别从世界和机身相对位置差计算。这里是运动学恒等式，不能独立确定内力。

|地图|模型|轮阻尼|机身前移|相对后收|轮心前移|轮关节转动代理|随腿转动代理|
|---|---|---:|---:|---:|---:|---:|---:|
"""
    for z in components:
        report+=f"|{z['id']}|{z['model']}|{z['wheel_kd']:.0f}|{z['shift_mm']:.2f}|{z['fold_mm']:.2f}|{z['hub_mm']:.2f}|{z['joint_roll_proxy_mm']:.2f}|{z['carrier_proxy_mm']:.2f}|\n"
    report+=f"""
原坐下轮阻尼 5 下，腹底接地前已有 {span(base5,'shift_mm',1)} mm 前移，相对后收占约六成。其余为轮心前移，主要与小腿携轮转动的方向和量级吻合。按车轮半径 108 mm，将轮体在世界坐标系的角速度分成轮关节自身和随上级结构转动两项，沿初始侧向投影积分，得到表中两个代理值。轮胎、倾斜和间歇接触都会影响滚动关系，四轮均承载的时间比例为 {span(base5,'all_loaded_fraction',3)}。两项是近似解释，不等同于直接测量滑移。撤掉主动轮阻尼使 SR9 前移减小、fit1 增大，不能把大部分位移归咎于轮阻尼释放。未做腿部几何扰动，接触和姿态的因果贡献仍有耦合。

同样取坐下最初 5 秒，把原始关节反馈和 IMU 回代名义轮心几何。取原始板时的实际可用范围，不外推。下表的实机后收为模型几何反算，轮速代理为四轮带符号平均，正负可抵消。实机没有水平定位真值，未将代理相加当作实机前移。

|记录|模型|实机后收 mm|仿真后收 mm|实机轮速代理 mm|仿真轮速代理 mm|实机随腿代理 mm|仿真随腿代理 mm|
|---|---|---:|---:|---:|---:|---:|---:|
"""
    for r in common:
        report+=f"|{r['record']}|{r['model']}|{r['real_fold_mm']:.2f}|{r['fold_mm']:.2f}|{r['real_joint_roll_proxy_mm']:.2f}|{r['joint_roll_proxy_mm']:.2f}|{r['real_carrier_proxy_mm']:.2f}|{r['carrier_proxy_mm']:.2f}|\n"
    report+="""
## 复算和证据

只运行本地 CPU。前 3 个生成步骤要求新目录或未生成子目录。核对已有档案只运行最后的报告步骤和散列核验。原始来源在设计.json，NPZ 为状态和法向力等诊断，不含可执行动作文件。实录核对中的真实旋转、陀螺和轮速来自板端原始记录，按名称映射顺序 FL、RL、FR、RR。时间单位 ms，位姿为世界坐标 xyz 加 wxyz 四元数，角度、速度为 SI 单位，接触分组顺序见 NPZ 标签。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
out="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/失联姿态01"
"$py" -m unittest discover -s unit_tests/task_p30w_s2r_dispatch/crouch
"$py" -m s2r_dispatch.crouch_run "$out"
"$py" -m s2r_dispatch.crouch_real "$out"
"$py" -m s2r_dispatch.crouch_effect "$out"
"$py" -m s2r_dispatch.crouch_report "$out"
(cd "$out" && sha256sum -c SHA256SUMS)
```
"""
    return report


def main():
    c.offline()
    dest=Path(sys.argv[1])
    info,rows,hist,effects,matched=verify(dest)
    facts=[]
    for v in rows:
        start={k:x for k,x in v.items() if k not in ('raw','sit','rise')}
        for k in ('raw','sit','rise'):
            a=dict(start,stage=k,**unpack(v[k]))
            for key in ['loop_height_mm','loop_leg_rad','loop_mm','loop_yaw_deg','full_support','longitudinal_mm','lateral_mm','last_half_s_mm']:
                a.setdefault(key,'')
            a['return_position_screen']=int(recentered(v[k])) if k=='rise' else ''
            facts.append(a)
    table(dest/'逐次.csv',facts)
    table(dest/'历史参考.csv',info['reference'])
    table(dest/'实录一致性.csv',[unpack(r) for r in hist])
    table(dest/'位移分解.csv',effects)
    table(dest/'实录轮心对照.csv',matched)
    put(dest/'失联姿态.md',describe(dest,info,rows,hist,effects,matched).encode())
    files=sorted(Path(__file__).parent.glob('crouch*.py'))
    put(dest/'复算.json',json.dumps({p.name:sha(p) for p in files},indent=2).encode())
    paths=sorted(p for p in dest.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    need(sum(p.stat().st_size for p in paths)<159000000,'storage')
    put(dest/'SHA256SUMS',''.join(f'{sha(p)}  {p.relative_to(dest)}\n' for p in paths).encode())
    print(len(paths),sha(dest/'SHA256SUMS'))


if __name__=='__main__':main()
