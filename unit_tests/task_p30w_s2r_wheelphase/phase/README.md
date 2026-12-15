# 第 71 层腿轮相位复验

仅对既有 C 场及冻结仿真做离线诊断。依据见 plan.md，结论见 报告（正式/报告.md）。从本工作树根运行，需原始包、原 URDF、冻结 SR9/full 和前层索引。所有新输出放入子任务下的新目录。两个正式计算副本逐字节核对，另对照先导补查，追加 10 ms 假设后 9 份原表均未变化。文件核验检查原始时间、速度越限与确认、前层髋事件、轮过零配对、窗口覆盖、 SQLite 内存导入和内容检查。

```bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t="$PWD/unit_tests/task_p30w_s2r_wheelphase/phase"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d="$t/recheck-$(date +%s%N)"
"$py" -B -m unittest discover -v -s "$t"
TMPDIR="$t" "$py" -Bum s2r_wheelphase.phase_run "$d"
"$py" -B "$t/核对.py" "$d"
sha256sum --quiet -c "$t/SHA256SUMS"
```

unit_tests/phase/evidence 按 UTC 排序。P1 至 P3 的第一轮 RED 27 项中 16 个断言失败，其后 GREEN 27/27。P4 冻结和判定 10 个断言失败后合跑 37/37。P5 至 P6 的 12 项中 8 个断言失败后合跑 49/49。P7 的 6 个断言失败后合跑 55/55。前层 gait 42/42、plant 38/38、main 44/44，共 124 项回归。最终单元和回归各 100%，均零断言失败、零错误、零跳过。只计末轮一次。未开展实机、接口、独立新场次或在线训练。
