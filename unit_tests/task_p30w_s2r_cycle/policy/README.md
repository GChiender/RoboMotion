# 单步指令重建与相位复核

从当前工程根执行。输出为新目录，已存在即拒绝写入。上一层及上两层结构须与原档相同，以便读取归档的自由基座轨迹。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
w=$HOME/Workspace/RoboDog/实验
g=手动双向三圈_20261212T100859Z
a="$w/P30W_动作整理/$g/主操作段_原频率.npz"
o="$w/P30W_仿真训练/$g/原厂策略闭环/周期复核/指令重建"
t=Tools/p30w_motion/s2r_cycle
"$p" -m unittest discover -s unit_tests/task_p30w_s2r_cycle/policy -v
"$p" -m unittest discover -s unit_tests/task_p30w_sim_real/policy -p test_turn_driver.py -v
"$p" "$t/policy_rebuild.py" "$a" "$o"
"$p" "$t/policy_rebuild.py" "$a" "$o" --frozen 7124246fecf8a11b5c0f88e4f4a6c6816c5ceba1fbb46efc3826dfe9ce7b9863
"$p" "$t/policy_phase.py" "$o"
```

输出目录 README.md 记录次组 1131/1156 的全轴单步命中与闭环相位误差。首组冻结 SHA 对应本次同机同源码。若复算请把 o 最后一层换为未占用的新名。

Linux x86_64，Python 3.11.16，NumPy 1.26.4，ONNX Runtime 1.30.0。两阶段 RED 分别 5/5、2/2 断言失败，GREEN 新增 7/7、原 Driver 5/5，合计 12/12，失败 0、跳过 0。仅验证单元、原档重放和同场复核，未验证新场次与硬件。参见 red.log、phase_red.log、green.log、evaluation.log。
