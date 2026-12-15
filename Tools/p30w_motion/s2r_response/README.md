# P30W 离线巡检与执行器响应复验

项目目标（项目目标.json） · 巡检地图（../../../unit_tests/task_p30w_s2r_coasting/main/巡检布局.html） · 步频相位看板（../../../unit_tests/task_p30w_s2r_response/chart/正式/步频相位.html） · 实测与仿真对照（../../../unit_tests/task_p30w_s2r_response/main/执行器响应.md） · 中断恢复（../../../unit_tests/task_p30w_s2r_response/renew/正式/报告.md）

目标是让 Agent 调度本台 P30W-C0-HW0D3 完成三站取证、异常停车、返航与归档。当前只在离线仿真中运行。混合架构与 GPTAgent 用固定本地提案验证流程，未测试在线服务。已有 107 类、352 张平面布局。32 张 U 图有 MuJoCo 三维空场记录。最近的动态突现只在四张图上测过，都需复核。本次在已有 32 张图上增加断线重启复验，不重复计入环境数。

## 在工作树根目录试跑

```bash
r=Tools/p30w_motion/s2r_response/rerun.sh
"$r" atlas
"$r" patrol U801 nominal
"$r" patrol U801 pivot
"$r" pending U801 pivot 6000
"$r" renew check
```

逐行运行。正常巡检应完成三站并返航。pivot 沿用 2 秒断线场景，REVIEW 退出码为 3。pending 从经过 SHA-256 核对的巡检库（../../../unit_tests/task_p30w_s2r_response/main/巡检.sqlite3）只读查询另一组断线重启试验，支持 U801 至 U832，阶段为 outbound、pivot 或 home，时长为 200 或 6000 ms。它显示历史待核编号，并以 3 退出。U801 的 pivot 示例为第 15 号，不能据此放行、补签收或重发。参数错误退出码为 2。review 仍显示旧适配器结果，用作对照。

renew check 从已存记录核对 192 次重启、32 条正常路线和 1536 个异常样本。renew verify 5 重跑模拟再比对。dispatch 核对既有判定，one 重跑单个三维挑战。三维动态通行与平面任务签收分项验收。

```bash
"$r" renew verify 5
"$r" routes
"$r" dispatch U801 1.8 5.6 0
"$r" one U801 right original
```

## 看本机数据与仿真差距

```bash
"$r" summary
"$r" scan full
"$r" check
"$r" simulate 8
"$r" periodic 8
"$r" cycle verify
"$r" drive verify
"$r" chart verify
```

scan full 复核历史 D 场 268,062 帧。超过 4 ms 的间隔拆段。12 条腿轴 q、dq、tau 同时连续重复三包且前后有更新，才计入完整组。每段先寻找 5 个间隔 256 包的组，再预测后续位置。全场复查（../../../unit_tests/task_p30w_s2r_response/main/全场复查.json）中 1,047 组均有轮轴变化。四段连续转向内 102 组，之外 945 组。该现象不能定位硬件故障或证明机械延迟。沿用原始包，不用插值抹平。下一场可运行 `"$r" scan /绝对路径/全场母源.npz`，要求 send_ns 为严格递增的整型纳秒，joint_names 为原机 16 个关节名，q、dq、tau 均为 N×16 的有限值，按原始采样顺序保存。

check 重评已存轨迹。simulate 复跑 27 组执行器设置、短窗和速度滤波，periodic 复跑采样时序及周期保持对照。数字为进程数。复跑使用既有 p30-sim2sim 环境、原机 URDF、原厂策略和本地数据，工作目录为临时目录。历史 C、D 仅用于开发。D 场策略前缀精确命中为 0/45。用实测反馈重建主动目标的命中率不能表示自由仿真的轨迹精度。现有候选均未通过逐轴筛查，继续以 SR9 为基准。

## 恢复与复验

```bash
q=unit_tests/task_p30w_s2r_response
sha256sum --quiet -c "$q/SHA256SUMS"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$q/main/verify.py"
"$r" restore
```

验证结果（../../../unit_tests/task_p30w_s2r_response/main/summary.json）包含 202 组回归。回读记录（../../../unit_tests/task_p30w_s2r_response/main/回读.json）覆盖 33 棵实验目录与重建的巡检库。restore 依赖本地历史增量链和母源。本轮源码和测试（../../../unit_tests/task_p30w_s2r_response/复验源码和测试.tar.gz）另存，包含全场补充复查，未打包原机模型、全部历史依赖或实测原始流。46 批本机清单（../../../unit_tests/task_p30w_s2r_response/main/备份目录.json）与 NAS 远端回执分开统计。NAS 尚未完成本轮远端备份和回读。

