# P30W · Agent 调度巡检

500 张环境目录（../../../unit_tests/task_p30w_s2r_station/main/环境目录.html） · 交互复盘（../../../unit_tests/task_p30w_s2r_station/main/逐站复核.html） · 实验结果与边界（../../../unit_tests/task_p30w_s2r_station/main/逐站复核.md） · 项目目标（项目目标.json） · 验证摘要（../../../unit_tests/task_p30w_s2r_station/main/summary.json）

目标是在不同场地完成三站取证、异常中止和返航。当前只允许本台 P30W-C0-HW0D3 的离线 MuJoCo 仿真。沿用原机 URDF、原厂策略、SR9、本机 p30-sim2sim 环境及实验资产。LangGraph 使用脚本生成任务提案。没有真实 GPT 请求、生产接点、设备通信或实机许可。

## 项目目标和验收顺序

|阶段|需要看到的结果|当前状态|
|---|---|---|
|1. 实机与仿真对齐|在封存的独立场次复验 IMU、16 轴、MIT 和起停时延。逐轴 ±4 ms 为初筛，跨界单列|四段历史横移未通过，继续校准|
|2. 运动与取证|至少 30 个不同布局。每图按顺序到三站并返航，站点误差上界不超过 80 mm 和 5°，保留原始证据|本轮 32 张单穿图通过，其他场景另验|
|3. 视觉与设备状态|用独立实拍核对定位、遮挡、时间偏差和报警。过期或不一致的证据拒签|双通道同时假正常可漏报，不能无人签收|
|4. Agent 调度|两条架构的计划、许可、执行、证据和复核可追溯。异常时停止派发，验证实际模型服务失联|脚本提案已回归，在线服务未验|
|5. 受控实测|锁定版本后另行授权，逐步校验单项动作与完整路线，失败保留记录并返回仿真修正|未部署，未启动|

第 2 至 4 阶段可以并行做离线开发。上线必须单独验证前置条件。本机巡检库只保存运行记录和索引，不向设备发送指令。

## 快速上手

在当前工作树根目录运行。只看结果时打开上面的交互复盘。在左侧选择 K601–K632，移动时间滑块，放大第三站。右侧可单独选择两张故障试验图、架构与输入情形。选择面板卡绿可看到第二站拒签，选择双假正常可看到误签。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_station/rerun.sh
"$p" summary
"$p" inspect K632
"$p" demo-route K601 K632
```

`demo-route` 每次从初态重新做物理积分，使用所选地图原有的离线提案架构和**模拟正常接点**。按列出的顺序执行，允许 1 到 32 个不同编号，每图可能要几分钟。核对参考轨迹、图像、站点许可和评分再处理下一张图。输出 JSON，COMPLETED 只代表离线复验通过。REVIEW 的退出码为 3，余下地图不执行。参数错误或复算进程失败也不放行。完整结果可查地图与签收（../../../unit_tests/task_p30w_s2r_station/main/全图签收/K632.json）。

## 同图对照和故障复现

```bash
"$p" fleet
"$p" queue hybrid K601 K614
"$p" demo gpt trip K614 K601
"$p" demo hybrid ok K601 K614
"$p" demo hybrid common K601 K614
```

逐行独立执行。只有 K601 与 K614 做过两种架构、八种输入的交叉试验。`queue` 默认无接点，在第一站拒签。`demo` 显式选离线输入。混合架构 hybrid 模拟本地提案超时后回退，gpt 模拟 GPTAgent 首次提案成功。两种架构共用控制与感知逻辑。

|参数|模拟输入|复核行为|
|---|---|---|
|ok|面板和接点正常|三站完成并返航|
|absent / red|接点缺失 / 相机红灯|第一站拒签|
|trip / stale / copy|面板卡绿但接点报警 / 过期 / 复制票据|第二站拒签|
|late|接点晚到|第三站拒签|
|common|故障但面板与接点同报正常|站内漏报，只有离线评分知道故障，扣住下一图|

**两个输入同时失真会漏报。** 不能把后验真值用作在线故障检测。原始试次和故障分项（../../../unit_tests/task_p30w_s2r_station/main/复核/逐项签收.csv）保留这一结果。真实部署前还需独立状态证据与跨场实测。

## 重建与核对

```bash
"$p" coverage
"$p" verify
"$p" check 8
"$p" simulate 8
"$p" tours 8
"$p" timing verify
"$p" lateral verify
"$p" drive verify
"$p" loc verify
```

- registry 从本机巡检索引重建可搜索的环境目录。coverage 重新生成新布局，核对累计 500 组场景标识、形状与厘米栅格唯一性。累计 115 个布局标签，尚未统一复跑所有历史场景。
- verify 复核原始执行记录、站点照片、两种队列、32 图凭据、配对表、离线页面和本地巡检库。check 重新评分主试验 96 条记录。simulate 从初态重跑这 96 条并逐字节比较，tours 另跑 32 条正常接点回归。参数为并行数，建议 8，最高 16。多个地图并行只用于批量回归。
- timing 核对实机指令时间，lateral 做横移动力学对照，drive 检验轮载相关滚阻，loc 复算后摄定位。依赖原始场次、本地模型与历史版本，源码包不含这些资产。可用 `"$p" prior summary` 追到上轮。
- 浏览器回归在已装 Playwright 的本机执行 `q=unit_tests/task_p30w_s2r_station/main` 后运行 `node "$q/check.cjs" "$q" --verify`。全套测试用例由 `bash "$q/regression.sh"` 运行，另需本机 isaaclab 环境。

## 索引和恢复

巡检 SQLite（../../../unit_tests/task_p30w_s2r_station/main/巡检.sqlite3） 存储实验索引。备份 SQLite（../../../unit_tests/task_p30w_s2r_station/main/备份目录.sqlite3） 存储本地备份批次和对象引用。恢复记录（../../../unit_tests/task_p30w_s2r_station/main/回读.json） 可核对路径计数和摘要。本轮复验包（../../../unit_tests/task_p30w_s2r_station/复验源码和测试.tar.gz） 和完整性清单（../../../unit_tests/task_p30w_s2r_station/SHA256SUMS）单独保存。工作树根执行 `sha256sum --quiet -c unit_tests/task_p30w_s2r_station/SHA256SUMS`。

```sql
SELECT count(*), count(DISTINCT family) FROM station_worlds;
SELECT site, base_deg, extended_deg FROM station_routes ORDER BY final_change DESC;
SELECT site, provider, receipt FROM station_tours WHERE site='K632';
SELECT site, event, provider, reason, alarm_signed FROM station_gate WHERE passed=0;
SELECT site, station, contact_reason, photo FROM station_stations WHERE contact_reason IS NOT NULL;
SELECT clip, pulse, enter_ms, leg_lo_ms, leg_hi_ms FROM station_lateral;
```

路径相对本机实验根 `$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z`。完整检出根执行 `Tools/robodog_lab/lab find '逐站复核01' --indexed-only --limit 3`。原始实验和备份留在原位置。运行 `"$p" restore` 会从本地备份逐版重建临时库，耗时较长。本轮使用已核验的第 43 层检查点重建第 44、45 层，与既有库及页面逐字节比对。远端上传和回读仍需 NAS 本机交互认证。只允许在授权目录新增并回读，禁止覆盖或删除。

下一步见项目目标的 next 项。优先复核轮速首动偏早及接点共因故障，保留独立整场留出，不以同场复跑判断真机已匹配。
