# P30W 的 Agent 巡检目标与离线验收

项目目标（项目目标.json） · 交互复盘（../../../unit_tests/task_p30w_s2r_sentinel/main/巡检提前量.html） · 99 类任务（../../../unit_tests/task_p30w_s2r_sentinel/main/全类核验/明细.csv） · 224 张布局（../../../unit_tests/task_p30w_s2r_reserve/main/环境目录.csv） · 完整性与测试（../../../unit_tests/task_p30w_s2r_sentinel/main/summary.json）

让 Agent 调度 P30W-C0-HW0D3 在授权区域完成三站巡检，逐站取证、记录异常、核对返航位置并归档。输入过期、失联或出现未覆盖风险时停止并交给人工复核。当前使用离线仿真，未连接设备。实际视觉识别、在线模型、自动蹲下和真机通行仍需独立验证。

## 目前能完成什么

|验证范围|通过证据|局限|
|---|---|---|
|99 类各一张静态图|99 次完成三站巡检，297 张合成面板中识别 66 次报警，返航误差 2.97 至 3.42 cm|20 ms 平面模型，模拟线速度响应，前向运动场地为空|
|同样 99 张图途中断联|99 次退回复核。模拟停稳 720 至 740 ms，继续移动 2.40 至 2.59 cm|在首次达到触发速度后切断模拟连接，不能推算实机制动距离|
|224 图双侧视线|各选一处横穿位置。78 图两侧都有至少 900 ms 连续前摄几何视线|段首固定对正，缺少动态相机识别验证|
|8 图动态闭环压力|7 次新空场和 17 次横穿符合全部条件。124 次横穿中 93 次返回、44 次入区前都已确认停稳|14 次新路突现全部失败，N417 无可行路线，八图均需复核|

平面任务用 LangGraph 接收本地规则给出的行动提案，按目录顺序每类取第一张图，独立检查了 87,490 个事件、872,920 次 20 ms 运动采样和 2,046 份动作回执。正常任务还核对了 99 份 SQLite 账本。仿真再次生成的压缩时间戳可能变化，先验证各自的压缩文件摘要，再比较解压后的完整轨迹、图像、验收明细和汇总。查阅核验摘要（../../../unit_tests/task_p30w_s2r_sentinel/main/全类核验/汇总.json）。

动态测试沿用原机 URDF 衍生的 MuJoCo 模型与已有策略，混合架构、GPTAgent 均由离线脚本提供高层意图。逐拍回读测距、双路模拟 RGB、16 轴 MIT、机体运动和两层许可。只在仿真中测试理想附加全向测距。横穿路线和时刻由世界生成器掌握，控制器只使用模拟观测。详见提前量与巡检（../../../unit_tests/task_p30w_s2r_sentinel/main/提前量与巡检.md）和左右侧结果（../../../unit_tests/task_p30w_s2r_sentinel/main/核验/两侧.csv）。

## 复跑与查询

从当前工作树根目录执行。以下入口只操作本机临时目录和已有离线模型。命令行的 offline-ok 只表示在预检测试中假设模拟输入健康。

~~~bash
r=Tools/p30w_motion/s2r_sentinel/rerun.sh
"$r" list
"$r" sweep
"$r" routes
"$r" dispatch N411 wide offline-ok
~~~

- sweep 在全部 99 类做 198 次平面仿真。list 给出 224 图目录。routes 展示新路的八项结果。
- dispatch 仅查询离线资格。输入不足、历史证据摘要不一致或存在失败条件时返回 REVIEW 和退出码 3。没有启动仿真或设备的权限。当前没有获准路线。
- site 是独立的离线诊断入口。运行 `"$r" site N411 avoid_minusW1500` 复现从左来且提前 1500 ms 出现的一次通过。改为 `avoid_minusW1700` 可复现等待超时。通过只对该条试验有效。
- check 从原始记录重算 131 条新任务与 21 条旧对照。repeat 再跑 8 项抽查，simulate 从头运行 131 条。phase、camera、sight 分别复核电机时标、摄像头与静态地图。

巡检库（../../../unit_tests/task_p30w_s2r_sentinel/main/巡检.sqlite3）中 sentinel_runs 存放按任务的证据路径和结果，sentinel_cases 含未启动的请求。accepted 是联合判定。最远可用轨迹和规定档位有重叠，统计时只计一次。

~~~sql
SELECT site, side, lead_ms, reason, reserve_ms, overlap_ms, accepted, path
FROM sentinel_runs WHERE layout='new' AND sensor='wide' AND target=1
ORDER BY site, side, lead_ms;
~~~

## 真机差距和恢复

- 四轮与 16 轴复核（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/提前观测01/phase/相对时移.md）表明统一时移无法解释这批转向的左后轮偏差。历史复查自主分支腿位 47/48、轮速 8/16、陀螺 2/12 通过初筛。保留 a54，未改原始时间戳。不能认定仿真已匹配真机。
- 双摄标时（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/提前观测01/camera/出队与标时.md）复核 5,301 对历史实录，两路标时到出队的中位时间约 100 ms。尚未独立校准相机与 IMU 的物理时差。几何检查（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/提前观测01/sight/结论.md）单列视野和可用空间。
- 本机仿真恢复（../../../unit_tests/task_p30w_s2r_sentinel/main/回读.json）覆盖 61,979 个路径，恢复时逐层核对数据库与页面。命令为 `"$r" restore`。平面任务库（$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份/全类调度_20261212_01.sqlite3）单独保存 599 份文件，用 `"$r" unsweep` 可恢复至新目录。前者的 37 批本机总目录未包含后者。两者均未上传 NAS。
- 下一步先在盲区前选择有隔离空间的等待位置和备选路线，保留原有 500 ms 停稳、连续 2 秒净空和 8 秒停等要求。固定参数后再用未见布局和新实测场次验证。新增实测须具备同步的机体与轮速外部参照、相机曝光参照和驱动器内部时间记录。
