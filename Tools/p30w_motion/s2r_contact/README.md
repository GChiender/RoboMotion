# P30W-C0-HW0D3 轮轴响应、整机迁移和 Agent 巡检制动

按工作树根目录执行。使用本机既有 p30-sim2sim、isaaclab、系统 Python、原机实录、URDF、SR9、ONNX、Ruckig 和本项目此前仿真依赖。所有计算不需要设备或外部联网。原始批次与模型准备方法见相邻 s2r_transfer、s2r_recheck、s2r 的 README。本轮结果包含旧数据的回归，未引入独立实机场次。

## 运动重算

本段命令创建一个独立结果目录。复用已封存的指令时序和巡检试验文件，仅在需要重跑目录的独立副本上工作。

~~~bash
set -eo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
aux="$HOME/miniconda3/envs/isaaclab/bin/python"
j=unit_tests/task_p30w_s2r_contact
w="$HOME/Workspace/RoboDog/实验"
id=手动双向三圈_20261212T100859Z
o="$w/P30W_仿真训练/$id"
source="$w/P30W_动作整理/$id/主操作段_原频率.npz"
old="$w/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
scene="$o/原厂策略闭环"
ref="$scene/轮地复核01/static_frozen.json"
pol="$scene/指令分解01"
x="$(mktemp -d)"
s="$x/原厂策略闭环/轮轴响应01"
mkdir -p "$s" "$x/视觉"
echo "$s"
"$py" -B -m s2r_contact.wheel_fit "$source" "$ref" "$s/轮轴辨识"
"$py" -B -m s2r_contact.transfer "$source" "$s/轮轴辨识/frozen.json" "$scene/髋轴与角速度01" "$s/整机迁移"
"$py" -B -m s2r_contact.history "$source" "$ref" "$old" "$s/转向输入"
"$py" -B -m s2r_contact.body "$s/转向输入" "$s/轮轴辨识/frozen.json" "$s/短程对照"
"$py" -B -m s2r_contact.tune "$s/转向输入" "$s/轮轴辨识/frozen.json" "$s/短程对照" "$s/腿轴辨识"
"$py" -B -m s2r_contact.full "$s/转向输入" "$source" "$old" "$s/腿轴辨识/frozen.json" "$pol" "$s/整段核验"
"$py" -B -m s2r_contact.sustain "$s/转向输入" "$source" "$old" "$s/腿轴辨识/frozen.json" "$pol" "$s/整段辨识"
"$py" -B -m s2r_contact.stratify "$s/转向输入" "$s/轮轴辨识" "$s/腿轴辨识/frozen.json" "$s/整段辨识/frozen.json" "$s/分载核验"
"$py" -B -m s2r_contact.base_motion "$s/转向输入" "$s/分载核验" "$s/腿轴辨识/frozen.json" "$s/平动初值"
cp -a "$pol" "$x/原厂策略闭环/"
for dir in 制动辨识01 制动外推01 双模型制动01 时效分解01; do cp -a "$o/视觉/$dir" "$x/视觉/"; done
"$py" -B -m s2r_contact.catalog "$x" "$s/复核索引" "$x/重建.sqlite3"
/usr/bin/python3 -B -m s2r_contact.summary_plot "$s" "$x/重建.sqlite3"
~~~

## 对照方法

1. 轮轴与其他关节分开识别。自由转轴的角动量变化量等于净力矩积分。转动惯量 I 取 URDF 轴向主值，A 为等效附加惯量，v 为相对轮速，c 为支架沿轮轴投影角速度。逐段求解 (I + A) dv/dt = 3 g (v目标 − v) − b v − I dc/dt − f sign(v)。命令变化时按板端生效时刻切分。线性部分用指数更新，干摩擦按同一步长软阈值近似。支架速度由髋参考偏置、大腿和小腿角速率及旋转后的陀螺推算。拟合只看 D1，以各轮均方误差等权平均后取根。支架实测运动只用于单轮条件试验。整机积分不读任何后续反馈修正。
2. 四段 D 和四段 C 以实际发送时间和状态标识检查边界。短窗积分在板时最大步长 0.5 ms 处插入实际 MIT 变化，初始 IMU 同时检查主机接收时间。每窗单独重置。对照变量为初始平动速度、轮轴增益、转子惯量、被动项、时延及支撑参数。记录同一窗口的 20、50、100、200 ms 左右的四个前缀。D1 上的 149 个腿轴候选用固定随机种子 307 和两轮局部变化。按时长优化用种子 382，D1 左右各取指令后的 5 秒，126 组配置。目标与门限见 tune.cost 与 sustain.rank。时长有提高但 C 旧场退化，候选禁止作为实机或通用仿真基线。
3. 整段核验从指令前 200 ms 左右只取一次实测初态，按相同 MIT 积分到末段后 1.5 秒。D1R、D2R 与各自主组后半部分使用同一份实录。判失稳采用模拟 IMU 的绝对倾角，输出前段指标用仿真与实机的重力方向差。原厂策略自主闭环从模拟静立预热，控制只看速度历史与模拟状态。跨模式口径及实测屏蔽检查见 verify_long/复核.md。
4. 指令重建复跑见原厂策略闭环/指令分解01/复算.md。制动、制动外推和双模型试验按视觉下三份报告的复跑段落依次执行。GPU 优化的 ABBA 复测见视觉/时效分解01/时效分解.md，需用已有显卡环境。模型仿真、录像回读、GPU 时延和实机应用各自单列。

## 本机复验

~~~bash
for sub in axle policy grade grade/transfer grade/dual; do "$py" -B -m unittest discover -s "$j/$sub" -v; done
for sub in rgb verify_wheel; do "$aux" -B -m unittest discover -s "$j/$sub" -v; done
"$py" -B "$j/grade/dual/recover.py" "$o/视觉"
"$py" -B "$j/axle/restore_local.py" "$o/备份"
Tools/p30w_archive/p30w-backup validate
Tools/p30w_archive/p30w-backup check-all
~~~

测试及第三方复核入口位于上述 j 目录的 axle、verify_long、verify_wheel，使用同机历史数据的只读副本。数据库中 grade 的 208 项排除了引用的 88 项及 4 次事后局部归因。short 的 9216 项含 144 条分段结果、四个前缀、16 关节，同一实录多模型多前缀不能合并为独立样本。drive 是 40 条自主整机结果的 640 项轴指标。ticks 的 prior 是上轮基准，比较用当轮 original1、fused1、fused2、original2。恢复脚本按内容摘要提取六个新增目录，和本轮 SQLite、五份 CSV 逐字节比对，另校验各包。PostgreSQL 临时表恢复只覆盖 D 场。整个过程不连接 NAS，后续在授权目录只追加及回读。
