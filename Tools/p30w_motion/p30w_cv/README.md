# P30W 视觉请求 SDK 的离线版

所有输出都留在当前进程。依赖 Python 3.10 以上版本的标准库。没有厂商客户端、设备连接、专用协议或发布通道。这里的反馈、速度请求与时间只用于检查接口，不能推算实机位移、速度或制动距离。

## 自检与独立打包

从仓库根执行。打包会核对现有文件，同内容直接复用，不同内容拒绝覆盖。

```bash
python3 -B -m Tools.p30w_motion.p30w_cv
python3 -B -m unittest discover -v -s unit_tests/task_p30w_cv_sdk
python3 -B unit_tests/task_p30w_cv_sdk/package_sdk.py p30w_cv_sdk.zip
python3 -ISB p30w_cv_sdk.zip
python3 -B unit_tests/task_p30w_cv_sdk/verify_release.py p30w_cv_sdk.zip
```

自检返回本地转弯请求、终止零值、拒绝迟到请求和视觉超时状态。ZIP 可以运行，也可以作为 Python 模块路径。

## 接口

```python
from p30w_cv import Motion
from time import monotonic_ns

with Motion() as preview:
    accepted = preview.publish(1, monotonic_ns(), x=0.10, yaw=-0.18)
    preview.stop()
closed = preview.snapshot()
```

返回真值只表示进入单个待处理槽，更新帧可能先一步替换它。进入上下文后取新帧，使用递增帧号和同一单调时钟下的采集时间。首次处理时帧龄必须小于 100 ms 且小于保持期。默认保持 100 ms，显式配置范围为 1–250 ms。新帧、心跳和超时检查使用同一个写线程。停止后不会接受迟到请求。

已有最终决策记录时，`submit` 只接收完整、及时、无副作用的净空记录。采集时刻按接收时刻减处理延时还原。未知字段、遮挡、停车、门区事件和逆向请求都会终止本次预览。接口本身不验证记录来源。

`P30W` 只允许传入 `PreviewBuffer`。它检查合成状态、控制权、紧停标志、反馈时效、方向一致性和请求顺序。一旦发现失联、非法数值、队列溢出或方向不一致，会终止预览。测试里的状态与反馈均在内存中生成。
