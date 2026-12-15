# P65 至 P76 平地巡检验收记录

计划见 plan.md。先测试 12 张地图、旋转和镜像去重及违规点拒绝，再测双模型任务清单和收尾一致性。新增模块前分别保留 red.log、red_run.log 和 red_check.log，完成后见 first.log、green_run.log、green_check.log。复验见 final.log 及历史回归 regression.log，分别为 7/7 和 7/7。

主试验 main.log 对应 2026-12-12 14:47:44 至 14:49:44 UTC 一次运行，6 核。audit.log 对应同一组原始记录上的评分。verified.log 和 check_again.log 重新计算原始 CSV、校验时钟、面板、回执、合成事件、原版模块及旧记录交叉关系，文本结果相同。完整项目的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/新增巡检01/新增巡检.md 列出范围、统计、失败边界与复算方式。

script.sha256 相对于当前工作树根。SHA256SUMS 相对于本测试目录。地图框体和用例名只用于数字空间建模，实机数据及原始影像均未写入本目录。测试环境沿用工程中的本地 Python 3.11 仿真解释器。ONNX Runtime 由归档策略加载器临时读取 isaaclab 包，LangGraph 由 patrol30 适配器读取 patrol_agent 的本地环境。
