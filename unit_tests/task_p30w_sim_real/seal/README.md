# P30W 只采集、封存与验封

## 新场次只采不分析

当前工作树的原生入口支持 `record --capture-only`。主检出 `~/Workspace/RoboDog/Tools/p30w_motion/motion` 未同步该改动。旧快捷脚本 `步控只读采集.sh` 只接受默认参数和 `--profile`，不传递新开关。它用 exec 直接交给 motion，退出后没有额外分析步骤。不要用默认入口录盲场。

下面第一段仅供下次另行安排实机采集时执行。它会连接已登记的主板，只读订阅。请事先在独立记录中分配母场角色，标定和盲验分别新建场次。命令中的 capture 是本次唯一目录名，请为各自的场次分别留存。

```bash
tree="$HOME/Workspace/RoboDog"
capture="步控_$(date -u +%Y%m%dT%H%M%S_%NZ)"
session="$HOME/Workspace/RoboDog/实验/P30W_运动采集/$capture"
"$tree/Tools/p30w_motion/motion" record "$session" --capture-only
```

按一次 Ctrl+C 收尾，等待命令结束。新场的 session.json 中有 `"capture_only": true`。此路径跳过录后解码、自动截窗、历史查找、拟合及评分，原样返回采集程序的退出码。非零退出时保留原件并核对收尾，不要作为完整采集使用。即使正常退出也需要下一步独立封存。此开关与 `--profile` 不能同时使用。省略开关时原有自动分析行为保持不变。

本工作树后续自动选取历史训练场时，读取 session.json 后立即跳过带 `capture_only: true` 的母场，不再检查该场的分析目录和原始数据。旧元数据和显式 false 仍沿用原有选择逻辑。此保护只覆盖当前工作树的自动查找，不锁定手工指定的训练列表或主检出中的旧版脚本。冻结前不要向盲场手工执行 compare、calibrate、validate 或其他解码分析。两场分别使用 `--capture-only`，既有旧数据仅可用于开发回归。

## 封存

离线工具仅用于已完成的普通母场。原件保留在源目录，工具只新建一份本机私有清单，不复制、删除、覆盖或更改原始文件。清单里的场次 ID 和摘要也须妥善保管。会话参数只接受 `~/Workspace/RoboDog/实验/P30W_运动采集/` 下一个已知的普通母场目录名。不要传绝对路径或子目录。以下变量需填真实值。

```bash
tool="$HOME/Workspace/RoboDog/unit_tests/task_p30w_sim_real/seal/seal_session.py"
read -r -p '请输入母场目录名 ' capture
manifest="$HOME/${capture}_封存.json"
/usr/bin/python3 -B "$tool" seal "$capture" "$manifest"
```

输出仅为清单的 SHA-256。将这串值独立保管。清单必须位于本机用户主目录内、采集目录树之外，使用已存在的本人拥有且组和其他用户不可写的父目录，文件必须未存在。中途失败时产生的残缺文件不充当有效清单，使用新文件名重试。

## 验封

由独立记录提供摘要。不要把现场重算的清单哈希当成可信输入。验封不解析清单中的路径。以下命令不用重新执行封存。

```bash
tool="$HOME/Workspace/RoboDog/unit_tests/task_p30w_sim_real/seal/seal_session.py"
read -r -p '请输入待验母场目录名 ' capture
manifest="$HOME/${capture}_封存.json"
read -r -p '请输入独立保管的 SHA-256 ' trusted
/usr/bin/python3 -B "$tool" verify "$capture" "$manifest" --sha256 "$trusted"
```

成功返回 0，仅输出 `OK`。判断失败返回 2，不输出采集内容。验封仅证明此时白名单内文件仍与封存字节一致。

## 范围

- 检查当前用户私有母目录和 raw 子目录、两把采集锁、真实设备与传输标识、收尾元数据、关闭数量与连续文件名。带 parent_capture_id 或 parent_session 的子源不能单独算场次。拒绝软链接、文件硬链接、未关闭分片和不完整收尾。
- 白名单为 session.json、capture.json、events.jsonl、tunnel.jsonl、可选 markers.jsonl 和 frozen-input.json，以及 raw 下全部规范命名的闭片。锁只用于并发互斥。任何 raw 条目增减、白名单元数据增减或内容变化都会导致验封失败。其他目录和视频不纳入，不遍历其他场次。
- 仅解析身份和采集生命周期元数据。原始分片按压缩文件字节计算，不解压、不读帧、不校验模型实际文件。不会核验缺口、静立时长、相机对齐、五组是否有效或跨场独立性。
- 这份清单不提供加密、权限隔离、签名或防止事先查看的能力。验封不授予独立盲验资格，事后生成清单也不能证明该场从未参与调参。解码评分前仍需核对角色、母场身份和时间范围，冻结模型与阈值，并留存验封结果。

## 两场身份预检

在设备连接前独立登记两个母场角色。标定场先采，盲验场后采，二者都使用当前工作树的 `--capture-only`，采集完成后分别封存。以封存时另存的 SHA-256 作输入，在冻结模型前也可以运行此预检。它校验两份完整字节清单及必要身份元数据，不打开视频或解压原始分片。

```bash
dir="$HOME/Workspace/RoboDog/unit_tests/task_p30w_sim_real/seal"
read -r -p '标定母场名 ' a
read -r -p '标定清单的独立摘要 ' ha
read -r -p '盲验母场名 ' b
read -r -p '盲验清单的独立摘要 ' hb
/usr/bin/python3 -B "$dir/pair.py" \
  --calibration "$a" "$HOME/${a}_封存.json" "$ha" \
  --blind "$b" "$HOME/${b}_封存.json" "$hb"
```

校验母场 ID 不同、同型号与 URDF 摘要、主机墙钟采集区间有序且分离、同一次主机启动下单调时间也分离，以及没有完全相同的压缩分片。相同型号和 URDF 无法证明实物是同一台，重新压缩也可能改变文件摘要。仍需核对实物标识和固定载荷，解封时复验原始包、板端时间、来源重叠、三路缺口和每组有效性。录制终端的首次 READY 只说明收到三个话题，不能证明连续 60 秒或授权运动。保留定向遥测时须随同母场登记，当前封存范围只覆盖普通母场白名单。
