# 冻结首阶段离线对照

先执行 test_quick.py，未实现时的失败见 red.log。实现后两项单测和四项原始双摄测试见 green.log、regression.log。以下命令从本工作树根目录运行，输出目录必须是未占用新路径。使用既有本机缓存和本地权重。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=$HOME/miniconda3/envs/isaaclab/bin/python
t=unit_tests/task_p30w_s2r_rgb/quick
base=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/实录巡检01
o="$base/本场检测/frames.jsonl"
out="$base/快路对照"
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m unittest discover -s "$(dirname "$t")/fresh" -v
"$py" -Bu -m s2r_rgb.quick "$o" "$out"
"$py" -B "$t/audit.py" "$o" "$out"
```

按原始文件散列与跨场标识检查全量逐帧结果。audit.py 从已冻结旧场和本场完整结果逐行比对，核对旧场归档首阶段输出和 96 帧标签，只检验图像是否出现人员。指标按照原片帧与双帧批次分别统计。禁止据此单独放行。旧场和本场复算都不计作新增独立验证场次。
