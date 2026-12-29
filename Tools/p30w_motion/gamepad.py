"""Local F710 layout preview. Unitless axes, no control or transport."""
import fcntl
import json
import math
from pathlib import Path
import struct
import time


PROFILE = Path(__file__).with_name("f710_ps5.json")
CHANNELS = {"ABS_X": "0", "ABS_Y": "1", "ABS_RX": "3", "ABS_RY": "4",
            "ABS_HAT0X": "16", "ABS_HAT0Y": "17"}
HAT = {"16", "17"}


def distinct(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("映射或输入中存在重复字段")
    return obj


def load_profile(mode=None):
    profile = json.loads(PROFILE.read_text(), object_pairs_hook=distinct)
    try:
        mode = profile["default_mode"] if mode is None else mode
        bindings = [profile["axes"][c] for c in ("x", "y", "yaw")]
        green = [b["axis"] for b in bindings]
        off = [b["off_axis"] for b in bindings]
        center = profile["left_center"]
        if (profile["device"] == "046d:c21f" and profile["deadzone"] == 0.05
                and center.keys() == {"ABS_X", "ABS_Y"}
                and all(type(v) is int and abs(v) <= 1638 for v in center.values())
                and mode in ("green", "off")
                and green == ["ABS_HAT0Y", "ABS_HAT0X", "ABS_RX"]
                and off == ["ABS_Y", "ABS_X", "ABS_RX"]
                and all(type(b["sign"]) is int and abs(b["sign"]) == 1 for b in bindings)):
            profile["mode"] = mode
            return profile
    except (AttributeError, KeyError, TypeError):
        pass
    raise ValueError("F710 摇杆映射无效，请检查设备、死区和三个模拟轴")


def validate_sample(values):
    if not isinstance(values, dict) or values.keys() != set(CHANNELS.values()):
        raise ValueError("需要完整的 F710 双摇杆和十字键六轴数据")
    for key, raw in values.items():
        lo, hi = (-1, 1) if key in HAT else (-32768, 32767)
        if type(raw) is not int or not lo <= raw <= hi:
            raise ValueError(f"轴 {key} 超出范围或不是整数")


def stick_travel(values, profile):
    """Signed forward and left deflections before deadzone, relative to measured rest."""
    travel = []
    for component in ("x", "y"):
        binding = profile["axes"][component]
        axis = binding["off_axis"]
        center = profile["left_center"][axis]
        offset = values[CHANNELS[axis]] - center
        span = 32768 + center if offset < 0 else 32767 - center
        travel.append(binding["sign"] * offset / span)
    return travel


def project_axes(values, profile):
    validate_sample(values)
    result = []
    deadzone = profile["deadzone"]
    # MODE swaps the physical stick and D-pad. Never blend or auto-select channels.
    travel = None
    if profile["mode"] == "off":
        travel = stick_travel(values, profile)
        for value in travel:
            if abs(value) <= deadzone:
                result.append(0.0)
            else:
                result.append(math.copysign((abs(value) - deadzone) / (1 - deadzone), value))
        # A diagonal should never increase the maximum translation or reduce yaw.
        length = math.hypot(result[0], result[1])
        if length > 1:
            result[0] /= length
            result[1] /= length
    else:
        for component in ("x", "y"):
            binding = profile["axes"][component]
            raw = values[CHANNELS[binding["axis"]]]
            result.append(binding["sign"] * raw if raw else 0.0)
    yaw = profile["axes"]["yaw"]
    raw = values[CHANNELS[yaw["axis"]]]
    turn = raw / (32768 if raw < 0 else 32767)
    result.append(yaw["sign"] * turn if abs(turn) > deadzone else 0.0)
    return result, travel


def map_axes(values, profile):
    return project_axes(values, profile)[0]


def translation_fraction(vector):
    return min(1.0, math.hypot(vector[0], vector[1]))


def read_local(profile):
    devices = list(Path("/dev/input/by-id").glob("usb-Logitech_Wireless_Gamepad_F710_*-event-joystick"))
    if len(devices) != 1:
        raise ValueError("工作站需要接入且只接入一只 F710 接收器")
    # Linux evdev getters only: EVIOCGID and EVIOCGABS. No grabs or writes.
    with devices[0].open("rb", buffering=0) as dev:
        bus, vendor, product, _ = struct.unpack("HHHH", fcntl.ioctl(dev, 0x80084502, bytes(8)))
        if bus != 3 or f"{vendor:04x}:{product:04x}" != profile["device"]:
            raise ValueError("设备与 F710 映射不匹配")
        layout = "仅离散方向，需绿灯亮" if profile["mode"] == "green" else "按幅度调速，需 MODE 灯灭"
        print(f"F710 · PS5 布局 · {layout}。仅预览驱动缓存，无法确认无线在线。无实机输出。")
        last = None
        warned = False
        until = time.monotonic() + 30
        while time.monotonic() < until:
            frame = {}
            for code in CHANNELS.values():
                raw = fcntl.ioctl(dev, 0x80184540 + int(code), bytes(24))
                value, lo, hi, *_ = struct.unpack("iiiiii", raw)
                if (lo, hi) != ((-1, 1) if code in HAT else (-32768, 32767)):
                    raise ValueError("F710 轴范围不匹配")
                frame[code] = value
            if frame != last:
                (x, y, yaw), travel = project_axes(frame, profile)
                analog = profile["mode"] == "off"
                if analog and not warned and any(frame[k] for k in HAT):
                    print("检测到方向帽输入。若只动了左杆，请核对 MODE 灯，方向帽无法提供幅度。")
                    warned = True
                labels = ("前进" if x > 0 else "后退" if x < 0 else "",
                          "左移" if y > 0 else "右移" if y < 0 else "",
                          "左转" if yaw > 0 else "右转" if yaw < 0 else "")
                action = " ".join(filter(None, labels)) or "回中"
                speed = (f"行程 前后 {travel[0]:+.1%} 侧移 {travel[1]:+.1%}   "
                         f"平移比例 {translation_fraction((x, y)):.1%}") if analog else "离散"
                print(f"前后 {x:+.3f}   侧移 {y:+.3f}   转向 {yaw:+.3f}   {speed}   {action}", flush=True)
                last = frame
            time.sleep(0.05)


def preview(args):
    profile = load_profile(args.mode)
    if args.local:
        return read_local(profile)
    previous = -1
    with args.replay.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=distinct)
            if (not isinstance(row, list) or len(row) != 2
                    or type(row[0]) is not int or row[0] < max(0, previous)):
                raise ValueError(f"第 {number} 行格式或时间顺序错误")
            previous, values = row
            result, travel = project_axes(values, profile)
            frame = {"time_ns": previous, "mode": profile["mode"], "preview": result,
                     "hat_active": any(values[k] for k in HAT)}
            if profile["mode"] == "off":
                frame["left_stick"] = travel
                frame["translation_fraction"] = translation_fraction(result)
            print(json.dumps(frame))
    if previous < 0:
        raise ValueError("没有输入样本")
