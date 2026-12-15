# P30W 的 Agent 调度与停车验证

项目目标与验收条件（项目目标.json） · 打开巡检对照页（../../../unit_tests/task_p30w_s2r_arrival/main/巡检对照.html） · 巡检数据库（../../../unit_tests/task_p30w_s2r_arrival/main/巡检.sqlite3） · [上轮基准](../s2r_frontier/README.md)

目标是让 Agent 为 P30W-C0-HW0D3 安排三站巡检，逐站检查停稳与取证回执，遇阻、失联或定位异常撤销运动许可并提交复核，最终返航归档。当前只在本机跑 LangGraph 和原机 URDF 衍生的 MuJoCo 仿真。混合架构与 GPTAgent 均使用固定脚本提案，没有向在线模型或机器人发请求。尚未验证实机停车、自动下蹲、现场视觉通行和跨场迁移。

## 查看一张地图

直接打开对照页，无需联网。先看 P04，点“接近校时”和“限时补偿”比较中止与返航，拖动时间条查看当前回执。选“仅看有中止的图”可以切到 P11。选“P11 · 补充”查看较长时序。轨迹每 0.5 秒取一点并保留终点，原始日志的控制周期为 20 ms。图中坐标用于事后检查。

在本机工作树运行以下任一单图命令。脚本会新建临时目录并打印路径。完成返回 0，待复核返回 3，其他错误需查看日志。验收记录保留参考摘要、签收、证据、动作及到位检查。最后一个例子会复现 P119 的位移报警。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_arrival/patrol.sh
"$p" --list
"$p" P04 混合架构 限时补偿
"$p" P46 GPTAgent 限时补偿
"$p" K207 GPTAgent 停车补偿 sr9 W
"$p" P119 GPTAgent 停车补偿
```

本入口省略策略时运行“接近校时”，旧入口与生产配置保持原样。P、F 组可比较接近校时、提前修正、停车补偿和限时补偿。F 组另有 fit1。K201 至 K212 的单图入口固定首次评估的前三版和 sr9，W 为平面，DW 为 −2.25° 坡面，两者均有低摩擦带。K 组限时版和 P11 补充时序单独通过批量复验查看。6 次命令行核验（../../../unit_tests/task_p30w_s2r_arrival/main/spots.json）中 5 次完成，P119 进入复核，全部与参考轨迹一致。两种脚本提案不构成两份独立动力学证据。

## 当前结果

完整报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/停车航向.md） · 逐图逐策略数据（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/对比/完整记录.csv） · 12 张新增布局（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/双地面/布局.csv） · 恢复和中止（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/对比/变化与中止.csv）

静态障碍布局按占用区域去重。P 组 124 张、F 组 32 张、K 组 12 张，共 168 张。地面、模型与策略变体均不增加布局计数。新增四类为陶瓷周转、仪表装配、小件分拣、洁具包装，每类三张。这里的环境是简化的几何和路线，尚未建模真实车间的全部外观、照明和人员运动。

|策略|历史 156 图完成|新增 12 图两种地面|历史图变化|
|---|---:|---:|---|
|接近校时|152|24/24|P04、P11、P46、P69 中止|
|提前修正|151|24/24|恢复 P46，新增 P111 和 P117 中止|
|停车补偿|154|24/24|恢复三张，新增 P119 中止|
|限时补偿|155|24/24，事后复验|恢复 P04、P46、P69，仅 P11 中止|

历史组采用 SR9、DW 和 D 时序，含训练图。新增几何在前三版冻结后生成，首次共 72 次。限时版追加 24 次，仅一条轨迹改变。总表 849 行中，188 行引用基准，361 行逐拍确认无控制变化后复用，300 行从头仿真，共 443 个不同的轨迹摘要。完成要求三站签收并返航，位置误差不超过 80 mm，航向不超过 5°，持续停稳 500 ms，并通过漂移检查。限时版历史组签收 468/468，完成 3,378/3,384 个阶段。单独签收不能代表任务完成。

- 预测训练（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/训练/逐图预测.csv）使用 16 张图的 336 组五分支样本。逐图留一的停车偏航平均绝对误差为 0.510°，提前修正导致整程完成数下降。
- 限时撤力（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/stress/限时撤力.md）在零速阶段检测向外偏转，限时施加差速前馈再逐步撤销。原有共同前馈可能仍在。P04 延停 100 ms 时达到 5.072°，24 个低附着长停分支全部超过 80 mm。继续保留默认策略。
- 长时序复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/long/长时序.md）显示 P11 原记录在 529.4 秒耗尽，完成 39/45。另一场 C 的 6,400 对双摄处理记录截短至 5,301 对时同样中止，长短组前 26,470 拍一致。长组在 615.2 秒返航，偏差 35.56 mm。此组使用模拟的 30 ms 收齐和实测处理时间乘 0.8，仅供分析，单列计分。
- 实际收包与识别（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/long/取证说明.md）保留双摄 12,800 帧索引。严格 IMU 夹帧匹配 6,326 对，按已收到的三路上一包匹配 6,382 对。交付图龄中位数 203.07 ms，P95 为 225.80 ms。原时序的 6,399 个相邻间隔均无法连续满足 250 ms 期限，且所有图像对均有障碍告警，20 个调度相位均未放行。缺少现场标注，告警正误待核。
- 制动与时钟（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01/contact/正式/制动约束.md）的 68 条同场预测表明，在约束轮轴力矩与净线冲量后，两次左转前 20 ms 仍差 0.304 和 0.079 N·m·s。IMU 窗口提前一帧会改变结论。保留原动力学，下一轮优先量测外部位姿、速度、接触和跨传感器时标。

## 查询与复现

以下查询可在巡检数据库上只读运行。路径相对于 `$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z`。帧索引的原始分段及包号对应 C 场原始采集目录，详见长时序取证说明。

```sql
SELECT variant, count(*), sum(strict), sum(steps), sum(tasks), sum(signed)
FROM arrival_runs
WHERE model='sr9' AND timing='D' AND surface='DW' AND site NOT LIKE 'K%'
GROUP BY variant;
SELECT site,variant,reason,min_deg,source FROM arrival_review ORDER BY site,variant;
SELECT * FROM action_vs_extended_stop ORDER BY site,variant;
SELECT sequence,camera,segment,frame_index,stamp_ns,imu_chunk,imu_line,
       state_chunk,state_line,target_chunk,target_line,pair_three,alarm
FROM timing_camera WHERE sequence=11099 ORDER BY camera;
```

在当前工作树根目录执行。使用本机 p30-sim2sim，重新测量 GPU 另需 isaaclab、冻结权重和原始双摄、遥测记录。保留完整工作树、上游代码与实验目录。源码包只含本轮代码、测试和精选结果，不含全部历史依赖或原始影像。

```bash
r=Tools/p30w_motion/s2r_arrival/rerun.sh
"$r" check
"$r" restore
u=unit_tests/task_p30w_s2r_arrival
bash "$u/main/regression.sh"
bash "$u/long/workflow.sh" verify
bash "$u/contact/verify.sh"
bash "$u/stress/replay.sh"
sha256sum --quiet -c "$u/SHA256SUMS"
```

`check` 校验封存清单、重新训练预测器、逐拍核验并比较汇总。需要从头重算候选与新图时可单独运行 `WORKERS=12 "$r" simulate`，保留临时输出。该模式复用已测的 C 时序和既有基准。本轮分批运行了各仿真模块。复核与恢复分别用 check、restore 验收。

`restore` 从本地内容对象复制 15 个目录的 30,251 个文件，校验清单、逐步重建 SQLite 和静态页面，再与成品逐字节比对。恢复日志（../../../unit_tests/task_p30w_s2r_arrival/main/restore.log）与四表校验（../../../unit_tests/task_p30w_s2r_arrival/main/validate.log）分开。备份包含上次接近串联和本次停车航向成果。恢复范围不覆盖整个原始项目。NAS 本轮无上传或回读收据。

## 进入现场前待补

首先用未参与调参的布局、不同附着条件、动态遮挡和时序扰动检验停车，并保留所有中止。实机数据需同载荷平地两场各至少五组，第二场封存，配合独立位置速度、轮地接触、相机曝光与时钟测量。后续还需要现场图像标注、在线调度验证和 NAS 本机交互认证。仅在授权 CV 部目录新增和回读，禁止覆盖与删除。

