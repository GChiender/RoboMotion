# P30W Agent 巡检 · 156 张布局的离线复验

项目目标与验收条件（项目目标.json）把 P30W-C0-HW0D3 的运控校验、任务调度、视觉和异常处理串在一起。目标是由 Agent 调度三站巡检，逐点取证签收并返航。遇阻停止，失联或定位异常撤销许可、转人工复核。当前状态为离线开发，未部署、未接真机，未验证自动下蹲。

打开路线和中止回放（../../../unit_tests/task_p30w_s2r_frontier/main/接近校时.html） · 首轮策略对照（../../../unit_tests/task_p30w_s2r_frontier/page/交互巡检.html） · 巡检数据库（../../../unit_tests/task_p30w_s2r_frontier/main/巡检.sqlite3）

## 自己跑一次

在本机工作树根目录运行。已有 p30-sim2sim 环境和原始实验目录必须可读。两种提案均由离线脚本生成，LangGraph 处理任务，MuJoCo 计算动力学反馈。每次新建临时目录保存轨迹、站点图像、签收和验收记录。返回 0 表示完成，3 表示待复核。未指定方法时保留原策略。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_frontier/patrol.sh
"$p" --list
"$p" F22 GPTAgent 接近校时
"$p" F29 GPTAgent 接近校时 fit1
"$p" P31 混合架构 接近校时
"$p" F04 混合架构 参考校时
```

抽查记录（../../../unit_tests/task_p30w_s2r_frontier/main/spots.json）有 12 次，含串联方法封存前 2 次内部调用。全部轨迹与对应基准一致，包括 4 次中止。两条路径共享提案内容与执行器，无法据此评价在线模型。

## 哪些图是第一次跑

新增八类 32 张地图（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/巡检新图01/留出地图.md）与历史 124 图做了连续几何去重。纸品、服装、医疗后勤、维保、展馆、印刷、园艺、食品仓储各 4 张。场景是不同障碍、绕行线路与三站任务的简化平面，图像用既有模板。只留出地图形状，未留出传感器或实机场次。每次均需完成全程、签收 3 张图和返航，原门槛保持 80 mm、5° 并计入估计余量，停稳窗口 500 ms。

|试验|基准|调整后|能说明什么|
|---|---:|---:|---|
|新图 SR9 首次比较|26/32|30/32|直线防滑与 100 ms 参考校时各恢复四图，直接使用迟到值仍为 26|
|新图 fit1 首次比较|31/32|31/32|换动力学后未见直线防滑额外收益|
|新图 SR9 开发复验|仅校时 30/32|32/32|复用已训练的接近策略并筛选，F22、F29 完成|
|相同新图 fit1 开发复验|原策略 31/32|32/32|F22 恢复，不能重复计算地图数|
|历史 SR9 开发复验|原策略 117/124|120/124|P19、P31、P129 恢复，无新增中止|

首批结果（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/巡检新图01/新图巡检与参考校时.md）包含 192 次新图和 60 次历史图任务。100 ms 是给停车位置参考额外施加的延迟，只接纳停段开始后的采样，不代表实机网络或电机时延。另做 204 个强制停车分支，含 144 条不同位姿序列。低摩擦系数 0.04 持续两秒时，六处即便开启直线防滑仍全部滑过 80 mm。

补充复验（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/接近串联01/接近串联.md）有 220 次任务，包括 32 次不加保守筛选的对照。冻结 P01–P16 上训练的策略，保留原阈值，额外复核第一处改变前的状态、观测、MIT 和力矩。组合策略在 SR9 上完成 152/156。F22 和 F29 最小航向余量约 0.121°、0.400°。P04 转动漂移、P11 序列结束，均未完成返航。P46、P69 到位超限。地图都已使用，结果用于开发回归。

## 怎么复算与恢复

```bash
a=Tools/p30w_motion/s2r_frontier/rerun.sh
"$a" check
"$a" policy
"$a" restore
unit_tests/task_p30w_s2r_frontier/main/regression.sh
bash unit_tests/task_p30w_s2r_frontier/eye/replay.sh replay
bash unit_tests/task_p30w_s2r_frontier/yaw/verify.sh
```

check 和 policy 读取两批封存轨迹并重算对照，restore 在临时目录从本地对象副本恢复。三项都已通过。完整重跑入口为 `"$a" simulate` 和 `"$a" combine`，本次分别执行各批次的生成和评分模块，未再以这两个包装命令重复整批。回归 96 组共 1,556 项通过，其中新增 88 项。另在本机 Chromium 用 5 种宽度检查回放和筛选。

主批次回读（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份/仿真增量/4e98033e3c4b9defdabcc8b3312bfc15d78ed8cb4e0a52bf11f4ff1f515c6e45/本地只增回读.json）覆盖 55,597 路径、33,240 个内容对象及索引。实际演练从其中 13 个目录恢复 20,564 文件并重建基础数据库和首轮网页。补充本地副本（../../../unit_tests/task_p30w_s2r_frontier/main/补充回读.json）单独恢复 3,751 项和清单，尚未计入主批次。整合索引有 229 表、18 视图、185,727 行源表数据，重建摘要一致。PostgreSQL 本地恢复核对 1 场、268,062 条关节、107,231 条 IMU、10,602 条事件。依赖本地既有包、数据和运行环境。本机不同目录不能防整盘丢失，NAS 尚无回读收据。

用 SQLite 打开巡检数据库后，可复算地图库规模和中止原因。combined_trials 按轨迹摘要联到 files，索引中的相对路径以 实验目录（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z） 为根。巡检首批、低摩擦、视觉和动力学见 fresh_routes、angle_limit、friction、recovery、motion_fit。

```sql
SELECT model, substr(site,1,1) AS series, SUM(strict) AS finished,
       COUNT(*) AS trials, SUM(signed) AS receipts
FROM combined_trials WHERE version='screen' GROUP BY model,series;
SELECT site,reason,steps,tasks,signed,path FROM combined_review WHERE version='screen';
```

## 仍需的证据

- 制动力矩（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/制动力矩01/制动力矩.md）的两次左转在前 20 ms 分别缺约 1.36、1.22 N·m·s 的偏航制动冲量。腿目标变准后轮速和偏航仍未贴合，保留原模型。四个事件都已用于开发，不能确定 16 轴各自延迟。
- 双摄与惯性（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/过渡恢复01/过渡恢复.md）重放同场两次过渡，按故障与相位扩展为 480 项，检出从 52 增至 227，150 ms 内仍为 52。不能以此确认物理停稳或放行动作。
- 冻结策略后另留未见几何、动态障碍和地面。实机需固定载荷和地面，两场各至少五组并封存第二场，外部位姿、接触和曝光同步。现场识别标注、在线 Agent 验证、NAS 本机登录与授权目录核实仍待完成。

