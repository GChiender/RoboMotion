# 本机双向四段旋转自由基座核验

P1 以 02 至 07 完整输入的原始板时切组，组起算为首个长转前 200 ms 之前或同时的最新反馈，终点为末个回零后 1500 ms。两组无重叠，前一段平移的 MIT 16.88 ms 缺口不在训练或留出区间。P2 关节次序、状态码、板时跳变和输入长度必须拒绝异常，主机接收抖动单列，不在传输质量上标通过。P3 只给物理核初始状态和 MIT 数组，后续观测不进入积分器，不能修改反馈来提高分数。P4 相对航向采用连续增量，跨 ±π 不折叠。P5 每个候选只读第 1 组，按预定准则冻结后一次性比较第 2 组。普通 MuJoCo 仿真不验证场地、机身平移真值或实机控制。

原机指纹 9806f99e，板时实测 3978e0e4。主模型为原厂无附加阻尼、原生 0.5 ms 最大步长，遇有效指令变化切步。第二基线为之前冻结的 ref_j，记录四髋 4 ms 输入延迟和固定原厂被动阻尼，历史下肢干摩擦沿用。轮地滑动摩擦 0.5/0.7（地面与轮面原值），轮轴被动阻尼 0/0.5/1/2（0、1、2 来自历史试验，0.5 为中点），统一额外轮指令延时采用 0/1/2/3/4/5 ms。两阶段小预算搜索，先将延迟固定为 0，轮地摩擦与轮阻尼 8 格，取最优再按 1 ms 搜索轮轴延迟，使用相同期令时间网格。另将保留出厂参数方案。全程固定髋轴被动阻尼 1，MIT kp、kd 读取实录。损失取两方向的累计航向 RMSE / 90°、陀螺 Z RMSE / 1 rad/s、倾斜方向误差 RMSE / 10°、腿轴位置 RMSE / 0.10 rad、轮速 RMSE / 1 rad/s 的和，先按跌倒（绝对倾角超过 45°）分组，优先未倒，误差低者优先，保留末角和全通道分项。该损失为排序尺度。不能据此认定过关。组内不重置。

## 复现和核验

以下命令从工作树根目录运行。首次导出时使用默认目录。复做时保留原档并添加 P30W_REPLAY_OUTPUT 指向新目录。依赖原机资产、历史参数卡和当前采集转换数据，路径见 p30_pair.py。模型来源由原有 replay_group、dynamics 加载并校验。

```bash
set -e
c=Tools/p30w_motion/s2r_physics
u=unit_tests/task_p30w_s2r_100859/physics
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="Tools/p30w_motion:$c:$u"
"$p" -B -m unittest -v test_probe test_scores test_replay100859 test_right
PYTHONPATH="$PYTHONPATH:Tools/p30w_motion/tests:unit_tests/task_p30w_sim_real" "$p" -B -m unittest -v test_replay test_command_dynamics test_joint_response test_admission test_edges test_support
export P30W_REPLAY_OUTPUT="$(mktemp -d $HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/物理回放/复现_XXXXXXXX)"
for stage in launch score_case report probe right_only verify
do
    "$p" -Bu "$c/$stage.py"
done
/usr/bin/python3 -B "$c/plot.py"
```

冻结后补做两项诊断。probe 检查已经冻结的三套参数的接触力，核对前缀与已有模拟逐值一致。right_only 令每个右转独立从实测初态出发，解决原始物理模型在左转中已倒地导致无法评价右转起动的问题。各复核未用于重新拟合。verify 核验全量轨迹并导出不含预热的首秒时刻表，plot 绘制同场第二组对照。报告为人工据数整理。验证通过仅说明程序、数据和回读符合预设条件。
