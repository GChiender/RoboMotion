"""从仓库根用 Python 3.10 以上运行本文件。仅在进程内预览合成请求。

示例读取仓库内的离线版本，不依赖额外的压缩包、视觉工程或厂商库。
检查首帧、后续转向请求、停车后的零值和迟到请求，无实际运动输出。
"""

from pathlib import Path
import sys
from time import monotonic_ns, sleep

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Tools.p30w_motion.p30w_cv import Motion


def show_preview(drive, frame_id, expected):
    """仅为展示等一次本地记录。实际 CV 回调不等回执。"""
    deadline = monotonic_ns() + 500_000_000
    while monotonic_ns() < deadline:
        status = drive.snapshot()
        if status.last and status.last.frame == frame_id:
            if status.last.axes != expected:
                raise RuntimeError(status)
            print(f"预览帧 {frame_id}  x, y, yaw = {status.last.axes}")
            return
        if status.closed:
            break
        sleep(0.001)
    raise RuntimeError(drive.snapshot())


def planned_velocity():
    # 用合成的新帧依次演示前进、行进左转和停车。
    with Motion() as drive:
        for frame_id, yaw in ((1, 0.0), (2, 0.18)):
            captured_ns = monotonic_ns()
            if not drive.publish(frame_id, captured_ns, x=0.10, y=0.0, yaw=yaw):
                raise RuntimeError(drive.snapshot())
            show_preview(drive, frame_id, (0.10, 0.0, yaw))
        drive.stop()
        if drive.publish(3, monotonic_ns(), x=0.10):
            raise RuntimeError("停车后仍接纳了运动目标")
    return drive.snapshot()


if __name__ == "__main__":
    result = planned_velocity()
    if (
        result.reason != "stop"
        or not result.closed
        or result.zero_failed
        or result.last is None
        or any(result.last.axes)
    ):
        raise RuntimeError(result)
    print(f"本地预览结束  {result.reason}  {result.last.axes}  未连接实机")
