# RoboMotion

P30W 轮式四足机器人运控研究工程。采集程序按板端时间关联 IMU、16 轴关节反馈与 MIT 指令，仿真工具复现同段输入，训练程序使用核对过的片段做离线行为克隆。

此仓库发布源码、测试与技术文档。完整巡检场景需要另行准备有权使用的原厂资源和实验数据。仓库中可以直接运行的离线检查见下表。

## 转向与停车复核

[连续回放结果与检查入口](docs/turn-replay.md) · [解析控制器](Tools/p30w_motion/core_v03/) · [失联锁停与速度仲裁](Tools/p30w_motion/velocity_owner.py)

把四段输入连起来后，轮速反馈更接近参考记录，偏航误差却增加。新增复核把停顿时长、再启动和回零后的余转分开比较。手柄与 SDK 的候选输入可以在本地用合成记录检查。

## 快速验证

推荐 Linux 和 Python 3.11。在仓库根目录执行以下命令。三组检查均不连接机器人、数据库或归档服务器。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 mujoco==3.3.7 pexpect==4.8.0
./scripts/test_offline.sh
./scripts/test_mujoco.sh
./scripts/test_capture.sh
```

| 入口 | 核查内容 | 测试数 |
|---|---|---:|
| [控制与导出](scripts/test_offline.sh) | 独立速度输入、组合转弯、轨迹拟圆、转向控制和导出 | 59 |
| [MuJoCo](scripts/test_mujoco.sh) | 合成机构的动力学、跨场次标定、髋轴固定阻尼与细步长搜索 | 22 |
| [模拟采集](scripts/test_capture.sh) | 身份校验、模拟 SSH、断流标记和分片收尾 | 10 |

可用环境变量 `PYTHON` 指定解释器。采集测试会有意触发缺包和不完整收尾，结果以 unittest 汇总为准。历史实验目录还包含依赖原始数据、专用环境或现场配置的复核脚本，请按具体模块选择。

## 工程入口

| 模块 | 用法与范围 |
|---|---|
| [数据采集与 URDF 回放](Tools/p30w_motion/README.md) | `Tools/p30w_motion/motion --help` 查看命令。按场次保存原始分片和事件，缺口与无法辨识的边沿单独记录。|
| [实机录制](Tools/p30w_motion/P30W单人采集步骤.md) | 旁路读取依赖匹配的 LatentOS SDK、本机站点配置和已核验的 SSH 主机指纹。原厂动作脚本具备下发指令能力，应与只读采集分开使用。|
| [MuJoCo 控制台](Tools/p30w_motion/p30w_console/README.md) | 34 个仿真场地、手动驾驶、自动巡检、半径拟合、16 轴反馈和 CSV 导出。手动模式的前进速度可调至 1.00 m/s，旋转速度可调至 0.70 rad/s。|
| [实机与仿真对照](Tools/p30w_motion/s2r/README.md) | 同段输入回放、模型辨识、姿态与关节误差分析。各 s2r_* 模块保留对应实验的时间、配置和来源检查。|
| [训练样本定义](unit_tests/task_p30w_rl_data/observations/说明.md) | 53 维当前观测、5 帧共 265 维历史、12 个腿位置与 4 个轮速度动作代理。|
| [离线行为克隆](unit_tests/task_p30w_real_bc/说明.md) | [训练程序](Tools/p30w_motion/real_bc/train.py)按动作片段划分训练和同场复核，校验来源摘要。历史实录缺少完整 PPO 轨迹信息。当前候选未接入闭环控制。|
| [历史采集工具](实验/) | P30W 总线与遥测读取、字段解码、时间对齐及早期核验程序。|

## 复现完整实验需要的资源

- **仿真与渲染**　P30W C0 HW0D3 的 URDF、网格、行走与站立策略、校准参数、场景清单和相应的输入摘要。前端依赖用 `npm ci --prefix Tools/robodog_lab/web` 安装。巡检调度依赖见 [requirements.lock](Tools/patrol_agent/requirements.lock)。
- **采集与训练**　需自行提供设备配置、SDK、样本与匹配的 PyTorch 环境。旧脚本沿用 `~/Workspace/RoboDog` 数据目录、`p30-sim2sim` 环境和历史实验编号。部分回归脚本还使用外部测试记录工具，可通过 `P30W_TEST_RUNNER` 指定。
- **复现边界**　原始数采、现场影像、模型权重、第三方 SDK、实机配置、归档服务与私有实验快照均未发布。部分视觉对照依赖另行部署的视觉工程。历史说明中的验收结果仅对应原实验，引用的二进制、运行目录或生成报告可能不在本仓库。数据来源校验应与实际实验版本一致。

[只增推送检查](configs/hooks/pre-push)可在本地使用 `git config core.hooksPath configs/hooks` 启用。
