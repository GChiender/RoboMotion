"""Interpret this specific frozen source only."""


def explain(data,groups):
    if data['task_sha256']!='8ed9eb61001b6911e8efa19a2fb2a424aee1a723dc5ad6af130d6181c15437af':
        raise ValueError('Revisit narrative for different recordings')
    g=data['counts']
    hist=data['intervals']
    def band(k):
        m=hist[k]
        return f"{m['lo']:g}–{m['hi']:g}"
    def interval(k):
        m=hist[k]
        return f"{band(k)} | {m['median']:g} | {m['n']}"
    slices='\n'.join(f"| {r['branch']} | {r['kind']} | {r['before_sample']} | {r['in_transit']} | {r['ramping']} | {r['zero']} | {r['clear']} |" for r in groups)
    return f"""# 目标横穿时，什么时候还能停下来？

48 次对时回放都由测距先触发否决，收到信号的同一控制拍开始收回速度指令。**36 次首轮相交中，10 次相交时任何告警都还没送到，26 次已经在降速或指令已归零。** 更重要的是，保持目标出现瞬间的位姿静止，仍有 {g['hit_onset_conflict']} 条会与横穿路径相交。单纯缩短处理时间无法解决这些位置冲突。

这些是 8 张已有仿真布局上的重复压力测试。每条任务的首次许可与非零请求均在第 3000 ms。起点 match 和 deeper 的横坐标分别为 1.0 和 0.8 m。matched 对齐出发相位，later6、later12 在此基础上把横穿再推后 600、1200 ms。两次横穿共享同一趟运动和一次制动。几何相交通用模型采用 0.994 × 0.616 m 矩形和半径 0.14 m 圆盘，没有碰撞反作用。结论只适用于这批记录，不能用作独立验证或真机放行。

## 首次相交在哪个阶段

| 起点 | 时刻 | 发送采样前 | 传输中 | 降速中 | 指令已归零 | 没有相交 |
|---|---|---:|---:|---:|---:|---:|
{slices}
| 合计 | 全部 | {g['before_sample']} | {g['in_transit']} | {g['ramping']} | {g['zero']} | {g['clear']} |

传输中含与采样同刻、还未送达的情况。首次相交在目标出现后 {band('hit_after_start_ms')} ms。deeper 的 N416 later12 在 9150 ms 出现的同一物理步已相交，9160 ms 首次测距取样，9180 ms 才能收到。降速中指三维速度请求已归零，实际指令还在逐拍减小。已归零的 18 条中有 {g['hit_zero_above_1cm_s']} 条相交前 10 ms 的平均平移速率仍超过 0.01 m/s。余下一条也未满足连续 500 ms 停稳。

**返向再穿有 {data['by_pass'][1]['hits']} 次相交，其中 {data['by_pass'][1]['still_before_hit']} 次在相交前 500 ms 已持续停稳。** 每个相交时刻均复核其前 500 ms 所涉及的完整控制窗，包括边界所在拍，平移峰值 ≤ 0.01 m/s、角速度峰值 ≤ 0.05 rad/s、实际指令全零、执行许可关闭。由此可见停车处也需要留出目标路径。

## 时延和提前量

| 时间段 | 范围 ms | 中位数 ms | 有效条数 |
|---|---:|---:|---:|
| 出现至入区 | {interval('appearance_to_entry_ms')} |
| 出现至首个实际发送的测距命中样本 | {interval('appearance_to_sample_ms')} |
| 测距样本至交付 | {interval('range_transit_ms')} |
| 出现至否决 | {interval('appearance_to_deny_ms')} |
| 否决至指令归零 | {interval('deny_to_zero_ms')} |
| 指令归零至停稳确认 | {interval('zero_to_stable_ms')} |
| 否决至停稳确认 | {interval('deny_to_stable_ms')} |
| 出现至停稳确认 | {interval('appearance_to_stable_ms')} |
| 入区至停稳确认 | {interval('entry_shortfall_ms')} |
| 出现至画面首次检出 | {interval('appearance_to_pixel_ms')} |
| 检出画面时间至视觉提前提示 | {interval('pixel_to_cue_ms')} |
| 检出画面时间至双路整对交付 | {interval('pixel_to_pair_ms')} |

- 36/48 出现时已在原始区内，只有 {g['deny_before_entry']}/48 能在首次入区前否决。停稳确认包含连续 25 拍共 500 ms 的证据时长。原位姿和时延曲线保持不变的算术回推下，否决最晚时刻为入区时间减去本条的否决至确认时长。把这个时刻向前取整至 20 ms 控制拍，需要比现有否决早 **{band('deny_shift_ms')} ms**。即使出现时立即否决，现有 {band('appearance_to_entry_ms')} ms 的几何提前量也短于记录中最快的否决至停稳确认时间。
- 对于出现即冻结仍会相交的 34 条，沿原轨迹向前回查最后一个假定静止后仍有正间隙的 20 ms 位姿，其时间比出现早 **{band('prior_offset_ms')} ms**。此处几何只检查两次横穿的 0.5 ms 离散取样。没有额外净空裕量，不能将最后正间隙拍直接用作停车点。回推和位姿冻结分别描述时间、空间两个约束，不能相加或作为可执行刹车保证。改动制动时机后，位置、入区时刻和传感观测都可能改变。
- 只有两个相交案例在出现及否决位姿冻结时仍有正间隙。match N418 later6 的余量从 13.36 降至 5.64 mm，实际最小间隙 −1.19 mm。deeper N415 later6 从 18.68 降至 8.26 mm，实际 −21.31 mm。后者在入区前 25.5 ms 已撤销许可，归零后 314 ms 仍发生相交。
- 后续仿真应先检查可停位置与横穿区域是否分离，再验证接近途中的提前观察。对当前方向无法提前看到的突现，保留禁入或绕行对照，不能把真值出现时间、后验相交时间或冻结结果作为策略输入。

## 实际能看到什么

从合成像素复算了 6768 对图像和提前提示。前向检出 {g['pixel_hit']}/48，后向 0/48。目标存在时每路各 1380 帧。前向有 824 帧检出、371 帧被投影深度裁掉、185 帧落在水平画幅之外，没有因红色像素少于 9 个而漏检的可见帧。11 条全程没有目标码的记录中，10 条前摄在每次曝光都不满足有效深度，余下 1 条还存在出画。后摄方向背向此次目标。近端裁剪条件来自合成投影，目标沿镜头方向的机体坐标减 0.30 m 后须大于 0.10 m。不能据此推断实机盲区。

对 36 条首相交记录，{g['hit_after_pixel']} 条在相交前画面已有目标码，仅 {g['hit_after_cue']} 条在相交前收到提前提示，{g['hit_after_pair']} 条在相交前收到整对结果。提前提示和整对交付的时刻来自已保存的纳秒时间，消费时间另向上对齐至 20 ms 拍。到达和控制拍可用须区分。实际否决在这两者之前。

## 查表

- 事件链.csv 每个任务一行。用 site、branch、kind 定位，trace 对应源轨迹摘要。命名带 ms 或 ns 的绝对时刻从任务起点算，带 to、after、lead、shift、offset 或 shortfall 的为差值，负的 hit_after 表示相交早于对应事件。空单元格表示未发生或不适用。
- sector_ms 为扩展测距扇区首次覆盖，range_raw_ms 为首个 20 ms 原始命中，sampled_ms 仅计真正发送的 40 ms 采样。传输延迟只有 20 或 60 ms，两样本可同拍送达，任一命中都否决。entry_ms 是更窄的原始占道区首入，hit_ms 才是几何间隙首次 ≤ 0。到达至否决为零表示同一仿真拍。
- stable_from_ms 为首个满足停稳连续段的起点，stable_ms 为确认时刻。body_speed 使用事件前 10 ms 位移除以时长，pre_hit_speed 为相交所在控制拍起点的平移速度。两者只帮助理解运动，停稳核验使用原物理子步峰值。freeze_onset_mm 和 freeze_deny_mm 按两次横穿轨迹计算固定姿态最小间隙。
- 横穿.csv 将去程和返程拆为 96 行，hit_stage 沿用首次制动的时序，still500_at_hit 另查相交前是否持续停稳。分组.csv 和统计.json 给出分层计数、分布与输入摘要。所有时间均属于离线仿真。
"""
