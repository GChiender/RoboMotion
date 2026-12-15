# 共同偏航误差复核

主试验见 plan.md，探索性独立双标记见 marker.md。只读旧仿真，没有任何动作、批准或外部设备调用。脚本和数据定义见归档视觉/共偏复核01/共偏复核.md。
- red → green 证据缺失默认拒绝、年龄、硬边界与原否决。
- protocol_red → protocol_green 镜像和动态输入。run.log 追溯原 8286 条基线。
- table_red → table_green 验证无资格升级及分母。table.log 对照。
- marker_red → marker_green 检验投影、无假设界与遮挡拒绝。marker.log 对照。
- verify.log 以相同原件重建所有结果并复跑单测。没有实机偏差界与真实外参精度结论。
