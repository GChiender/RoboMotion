"""Cross-check independently regenerated scores, then emit concise frame-ordered findings."""
import sys,csv
from pathlib import Path
from .yawcam_run import table,PRIMARY,NAMES
from s2r_passage.ground_eyes import require

def rows(path,name):
    with (path/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def index(data,keys):
    result={tuple(r[k] for k in keys.split()):r for r in data}
    require(len(data)==len(result),'duplicate')
    return result

def write_report(path):
    trials=rows(path,'回放')
    frames=rows(path,'图像')
    base=rows(path,'同窗')
    extension=rows(path,'同点')
    extra=rows(path,'亮度')
    ax=rows(path,'轮轴')
    require([len(v) for v in [trials,frames,base,extension,extra,ax]]==[13,130,260,130,78,1040],'coverage')
    d=index(base,'key camera window shift')
    e=index(extension,'key camera shift')
    h=index(extra,'key camera method')
    f=index(frames,'key camera seq')
    w=index(ax,'key camera window shift axis')
    results=[]
    for t in trials:
        k=t['key']
        for c in ['video0','video2']:
            s=(k,c)
            b=d[s+(PRIMARY,'0')]
            g=e[s+('0',)]
            require(b['status']==g['status'] and b['a']==g['a'] and b['b']==g['b'],'registration')
            require(all(b[j]==h[s+('original',)][j] for j in b),'LK changed')
            for n in NAMES:
                z=d[s+(n,'0')]
                require(int(f[s+(z['a'],)]['t'])-int(t['hold'])==round(float(z['start_ms'])*1e6),'clock')
                require(int(f[s+(z['b'],)]['t'])-int(t['hold'])==round(float(z['end_ms'])*1e6),'clock')
            def wins(values,metric):
                return sum(int(float(r[metric])>0) for r in values if r['status']=='ok')
            two=[d[s+(PRIMARY,str(x))] for x in (0,-20,-10,10,20)]
            many=[e[s+(str(x),)] for x in (0,-20,-10,10,20)]
            statuses=[x['status']=='ok' for x in two+many]
            require(all(statuses) or not any(statuses),'scope')
            r={j:b[j] for j in ('key','source_status','camera','a','b','start_ms','end_ms','status','real','gyro','sim','optic','wheel_rmse','real_free','sim_free','yaw_free')}
            r.update(overshoot=float(b['sim'])-float(b['real']),same_real=g['real'],same_sim=g['sim'],same_yaw=g['yaw'],
               shifts=sum(statuses[:5]),pair_sim=wins(two,'sim_margin'),pair_yaw=wins(two,'yaw_margin'),
               series_sim=wins(many,'sim_margin'),series_yaw=wins(many,'yaw_margin'))
            results.append(r)
    require(len([r for r in results if r['status']=='ok'])==25,'failure accounting')
    table(path/'主窗.csv',results)
    def d9(c):return d['D9',c,PRIMARY,'0']
    def rate(c,n):return w['D9',c,n,'0','RR_foot_joint']
    report="""# 实拍能否区分 D9 回零附近的额外余转

**D9 的画面支持继续检查 SR9 的制动姿态，不能据此把全部偏差归为偏航或右后轮。** 两侧各按自己的图像时间比较，保持前最后一帧至第 3 张非负时帧，仿真分别比 IMU 多转 2.76° 和 2.81°。三种画面匹配在忽略平移时都更接近 IMU。允许未知平移后，前摄评分会随匹配方法改变。

[主窗](主窗.csv) · [各帧和摘要](图像.csv) · [全部时移及截窗](同窗.csv) · [各轮积分和速度误差](轮轴.csv) · [同点预测](同点.csv) · [亮度与 SIFT](亮度.csv) · [原始输入和仿真摘要](回放.csv)

## 同一段发生了什么

本台 P30W-C0-HW0D3，D9 左转，左为正。四轮 MIT 共同进入零速且阻尼 5 为时刻零。video0 后摄、video2 前摄分别按各自画面的驱动板时加 11 ms，沿用历史比较规则。主窗都是 4914 到 4917 帧，起止相差约 300 ms，包含保持前最后数十毫秒。与既有共同保持后约 400 ms、实测 +3.393° 和仿真 +5.458° 的角速度积分不是同一个窗口，不做数值替换。

|镜头|起止 ms|纯转画面 °|IMU 航向 °|陀螺投影积分 °|同 MIT 仿真 °|右后轮实测 / 仿真 rad|右后轮速 RMSE rad/s|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for c in ('video0','video2'):
        a=d9(c);z=rate(c,PRIMARY)
        report+='|'+c+'|'+f"{float(a['start_ms']):+.2f} 至 {float(a['end_ms']):+.2f}|"
        report+=''.join(f'{float(a[j]):.3f}|' for j in ('optic','real','gyro','sim'))
        report+=f"{float(z['real_rad']):.3f} / {float(z['sim_rad']):.3f}|{float(z['rmse']):.3f}|\n"
    report+="""
- 从 4914 至 4915 帧，仿真比实测多转约 1.02°，包含约 65–70 ms 的保持前运动和保持后 30–35 ms。右后轮的仿真轮角已经比实测少约 0.124 和 0.128 rad。用 4915 至 4917 帧分析余下约 200 ms，航向差仍增加 1.75 和 1.79°，右后轮角差仅再增约 0.013 和 0.015 rad。只用首张保持后图会漏掉第一段。约 10 Hz 的图像不能定位第一段内的毫秒边沿。
- 仿真机身多转，右后轮累计轮角反而偏小。速度误差集中在短时过渡，不能把轮角比例直接用作机身偏航比例。应继续从同一段 MIT、关节状态、姿态和轮地接触查起。本文未获得实测接地力、平移或滑移。
- 轮角由观测轮速对时间积分，四轮分别列出。比较使用 500 Hz 左右关节原生时点及两个窗口端点，仿真按相同时点插值，轮速 RMSE 按该组采样点等权。姿态采用四元数球面插值和绕世界竖轴的航向差，另对机身角速度按实际倾角投影后积分。26 个主窗里两种实机航向算法最大差 0.0085°，IMU 内部两路有关联。

## 射线和未知平移

每路独立使用 D1 旧镜头及安装参数。半尺寸灰度图上以零位移开始双向 LK 跟踪，保留闭合误差不超过 0.75 像素、双向灰度误差不超过 18 的点。每格最多三个，须至少 18 点、跨度 180 × 70 像素，交错格的每半各至少 6 格、8 点。先在不输入 IMU 的条件下从视线估计相对转动，换算世界航向时借用首图的实机倾角。镜头模型曾使用 D1 惯导，不能把它视为外部真值。

1. 单对检验使用实测姿态、SR9 姿态、实测姿态只替换仿真航向增量、无旋转四个条件。把首图方向按给定相对转动换到末图，搜索共同平移方向。每点可独立选择正深度及无穷远极限，残差是末图射线到所有可行射线的最小夹角。一半格估方向，另半格评分，交叉后先取格内中位再取格间中位。近似方向搜索不能证明全局最优。这里的度数是射线夹角，与机身航向误差分列。
2. 追加同点检验要求首图角点和后面三张图都能配对。按候选姿态把后三张视线转回首帧。用训练格交替求解一个点对应一个非负倒距、每帧一组平移，残差为投影到观测方向法平面的偏移。留出格只用首两帧后续观测求倒距，预测第三帧，交换后计分。目标帧参与筛选可跟踪点，不能视作在线预测。倒距为零和预测到背面数分别列出。
3. D9 后摄、前摄原匹配分别保留 56、102 点。单对实机 / 完整仿真残差分别为 0.147° / 0.286°、0.199° / 0.258°。同点保留 57、98 点，实机 / 仿真为 0.108° / 0.204°、0.199° / 0.231°。窗口整体平移 −20、−10、0、+10、+20 ms 时，两种评分下完整仿真均比实测差。换成只替换航向后，单对后摄 −20 ms 出现反例。同点前摄原时移也几乎持平，实测 0.19874°，换仿真航向 0.19823°。这些平移只检验时间敏感性，未改原标时。
4. 原 26 个镜头主窗有 25 个可评分。其中实机残差低于完整仿真的单对检验 21/25，同点检验 22/25。实机优于仅换航向的则分别为 12/25、17/25。结果包含中止试次，非独立采集，不能解释为成功率。

## 可重复的反例

D10 后摄第 5030 与 5033 帧全幅灰度均值分别为 182.95 和 156.83。原 LK 仅支持 4 点。末图平移灰度均值后支持 64 点，独立的双向 SIFT 最近邻比检验支持 48 点。对应纯转近似 −3.671°、−3.560°，实测 −3.471°、仿真 −4.440°。亮度变化可能来自曝光或取景，现有材料不能区分。主结果仍保留 D10 后摄缺测。

D9 前摄以灰度调整和 SIFT 重测，纯转近似为 5.263° 和 5.190°。允许平移的单对残差反而更偏好仿真。灰度调整后实测 / 仿真为 0.187° / 0.145°，SIFT 为 0.271° / 0.209°。未知平移、景深、前景、曝光和点分布都会影响排序。不要从单目匹配直接选择仿真参数。

## 覆盖和复跑

使用 C 场 9 段、D 场 4 段。C14、C15、C17、C18 保留原中止状态。复算全部 13 条 120 ms 初态、零平移初速的 SR9 轨迹，逐一核对同一版 URDF、实测源、16 轴原始 MIT 输入及仿真状态力矩摘要。没有用保持后的实测状态重设仿真。130 张原始 JPEG 分别核对文件分片、驱动时刻及字节摘要，90 张另与历史帧索引交叉核对。记录的原始时刻为 V4L2 单调时钟和板端换算时间，MJPEG 分片未另造媒体 PTS。

执行工作树中的 unit_tests/task_p30w_s2r_continuum/yawcam/replay.sh verify 可从历史原料复算。仅保存数值和摘要。[运行环境与版本](来源.json)记录本机工具链。全部历史片段都曾用于开发。独立验收仍需标定侧视、俯视或外部定位，加上独立的曝光及板端时差依据。"""
    with (path/'报告.md').open('x') as out:print(report,file=out)
if __name__=='__main__':write_report(Path(sys.argv[1]))
