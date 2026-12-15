# P30W 巡检与实机数据复核

Agent 项目目标（$HOME/Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01/项目总目标.md） · 当前状态（项目目标.json） · 交互对照，80 张地图（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/巡检三组.html） · 逐图数据（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车定位01/逐图三组.csv） · [上轮](../s2r_corridor/README.md)

**决策**　保留原轮控、原到位门限和 fit1 动力学基准。后续优先验证停车时的环境观测，并补齐真实定位来源。当前只允许离线仿真。三站巡检、异常挂起与返航归档仍需真实视觉、独立场次和联网调度验证。LangGraph 本轮使用混合架构脚本和确定性建议，未调用在线 GPT，未部署或控制设备。

## 80 种简化环境

复核报告（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车定位01/停车定位.md）与新图几何（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车定位01/新图/地图.json）可核对三组输入。地图按 10 cm 占用几何、旋转和镜像去重。既有图使用相同 SR9、−2.25° 坡面、摩擦带、合成行人和面板，位置与航向、连续停稳和恢复条件保持原值。角度 110° 与 150° 表示每侧停车视场，机身安装朝向固定为 +45° 和反向。两种候选分别修改单一条件，不能按图拼接成功结果。

| 空间范围 | 基准 | 仅扩大视场 | 仅附加阻尼 |
|---|---:|---:|---:|
| 既有 70 种 | 63 | 64 | 64 |
| 新增 10 种 | 10 | 10 | 10 |
| 与基准相比 | — | 挽回 P42 | 挽回 P19、P42，新增 P82 拒绝 |

240 条主对照含旧档 70 条和本轮新跑 170 条，共 162 条不同全身序列。10 个新增环境在参数固定后用于几何留出。新图 30 个任务中 20 条不同序列，606 个步骤、30 次恢复逐子步合格，90 张模拟照片签收。真实相机没有验证对应的深度能力。

- P42 两帧之间的仿真机身位移 29.67 mm。扩大视场使位移上界由 51.39 降到 37.62 mm。P19 在原警报两帧降到 49.98 mm，完整路线复验仍在 200 ms 后超限。P82 改阻尼后到位角差与余量合计约 5.24°。
- 到位复验（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/到位复验01/到位复验.md）对 P31、46、69 的三处终止逐帧复现。P69 可用三种候选改善，其他布局新增拒绝。P46 曾通过导航，在下一步拍照时偏转又增加约 0.42°，保留未签收照片。
- 低摩擦同长对照（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车定位01/同长对照/单变量.csv）固定持续 1 秒。0.02 档 4 条均滑出 80 mm。0.24 档即使定位共因冻结仍放行 4 条，复验器在放行后下一拍截断。锁定坐标的复跑（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车定位01/坐标检查/复验.csv）在 500–540 ms 后全部挂起，挂起后没有新的运动命令。若仅依赖坐标数值不变，量化到 1 mm 会在80 条正常工况（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车定位01/坐标检查/精度.csv）中全部触发。此条件仅作仿真诊断。应核验定位源的估计时刻、更新序号与独立位移，未验证前不能据此自动放行。

## 仿真和本台数据的差距

姿态辨识（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/坡度辨识01/坡度辨识.md）用 6 个历史静止朝向分开固定等效旋转与场地倾角，另 4 个朝向的倾角 RMSE 从 0.378° 降到 0.185°。轮心高度 ±1 mm 已足以让固定滚转项跨零。330 个历史窗共 1,980 个预测通过截断复算，D2 首拍轮速 RMSE 由 fit1 的 0.337 降至 0.274 rad/s，上轮单角候选为 0.269。仍未达到 0.15 rad/s 初筛，且 100 ms 预测存在退化。

双路收包（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/双路时效复验01/双路时效复验.md）同一 380.922 秒内，457,559 个重复包载荷一致。若取实际先到包，主机超限由 69 降到 6 次，板端仍有 7 次。原交付 5,300 个间隔均无法连续覆盖。假设 27–35 ms 收齐且后处理耗时缩短 20%，最长无告警也只有 48.40 秒。P11 的 529.4 秒缺输入按原样终止。

本台记录（$HOME/Workspace/RoboDog/实验/P30W_运动采集/手动双向三圈_20261212T100859Z/capture.json）列出 IMU、关节、MIT、上层速度四个主题。机上备份的 OdometryData（$HOME/Workspace/RoboDog/实验/P30W_can3_相机_20261210T055907Z/主板文件/include/latentos/codec/odometry_data.h）列出发送时间、位置、线速度与四元数。元数据填充会把相同发送时间写入嵌套字段。机型 YAML 中仿真桥（$HOME/Workspace/RoboDog/实验/P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_config/robot/P30W/C0/HW0D3/common/echo/key/bridge/simulation.yaml）仅查到 latentos/sim/odometry，不能证明实机定位源可用。

**下次集中核对**　同地同载两场各五组以上，原厂起身、静立 5 秒、坐下，前后各 2 秒，第二场封存到参数冻结。准备标定的外部侧视和转向俯视，测轮高、地面坡度、地速和触地，补未截顶轮角、双摄曝光时标、独立定位与估计更新时间。保留 4 ms 逐边沿初筛和断流单列。NAS 需本机交互会话，仅授权目录追加并回读。

## 复验

从本工作树根目录运行，复用现有模型、环境及历史原始数据。源码增量包依赖上轮工程模块。第一条 Python 命令使用空目录恢复归档，比较数据库和网页字节。后续命令按 20 ms 控制拍重跑主对照和故障试验，约占数 GB。动力学、到位、双路实录的复算命令另见上面的三份报告。联合索引从完整检出查询。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
P=$HOME/miniconda3/envs/p30-sim2sim/bin/python
O="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z"
A=unit_tests/task_p30w_s2r_precision/main
"$P" -B "$A/restore_local.py" "$O/备份"
I="$O/备份/全场母源.npz"
H="$O/视觉/动静切换01"
C="$O/视觉/本台图像时序01"
F="$O/视觉/独立滑移01"
B="$O/视觉/视场巡检01"
R=$(mktemp -d)
echo "$R"
data=("$I" "$H" "$C" "$F")
"$P" -B -m s2r_precision.matrix "${data[@]}" "$B" "$R/视场" lens 16
"$P" -B -m s2r_precision.drag_run "${data[@]}" "$B" "$R/阻尼" 8
"$P" -B -m s2r_precision.extend "${data[@]}" "$B" "$R/扩测" 16
"$P" -B -m s2r_precision.matrix "${data[@]}" "$B" "$R/途中" late 5
for d in 视场 阻尼 扩测 途中
do
    "$P" -B -m s2r_precision.verify "$R/$d" "$H" "$C" "$B" "$R/${d}复核" 8
done
"$P" -B -m s2r_precision.fresh "${data[@]}" "$R/新图" 12
"$P" -B -m s2r_precision.score_fresh "$R/新图" "$H" "$C" "$R/新图复核" 10
"$P" -B -m s2r_precision.contact_scan "${data[@]}" "$R/途中" "$R/同长对照" 15
"$P" -B -m s2r_precision.repeated_run "${data[@]}" "$R"
"$P" -B -m s2r_precision.window "$B" "$H" "$R/观测区间.csv"
"$P" -B -m s2r_precision.results "$R" "$B"
~~~

通过 `bash unit_tests/task_p30w_s2r_precision/main/regression.sh` 可在本机复跑本轮使用的 70 组单测。控制模块复用工程环境，含 SciPy 的组调用 isaaclab。

本轮 SQLite（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/本轮.sqlite3）含 79 表和 4 视图，outcomes 按旧图与新增图汇总，changes 列出变化，restored_without_updates 保留原放行。可按 sources、files 和 fields 追溯原始表、校验值和字段。恢复记录（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/restore.log）实际恢复本轮 3,974 份文件和 2,807 份上轮证据，重建数据库与页面字节一致。PostgreSQL（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/postgres.log）按原场次重建四张临时表并核对未压缩内容。软件回归（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/summary.json）70 组 999 项，新增 59 项。单元测试通过不等于运动或部署通过。

本轮全量预检曾中止。核验冻结清单后用 本机恢复入口（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/staged.py） 完整重跑本地演练并刷新联合索引（$HOME/Workspace/RoboDog/unit_tests/task_p30w_s2r_precision/main/related.log）。只增回读回执（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份/仿真增量/dae94b91a2f54f39fe95c2d01a71d182e5d175a94f95ed1dca6967d92abc6fbf/本地只增回读.json）对应 34,838 份源文件、22,622 个唯一对象和 1 份索引，未上传 NAS。首次中止产生的 4,241 份临时副本已逐份与正式对象比对后清理。原始实录、对照和旧版本均保留。
