"""Interactive or headless MuJoCo replay of the continuous D04–D07 board timeline."""

import argparse
from contextlib import nullcontext
import json

import numpy as np
from core_v01 import real
from core_v01.__main__ import simulate
from core_v02.controller import Controller as V02
from core_v03.continuous import Controller as V031
from core_v03.settling import Controller as V035
from core_v03.idle import Controller as V037
from native import rms
from signals import HERE, check, need, digest

MODELS = {"v02": V02, "v031": V031, "v035": V035, "v037": V037}
PINS = {
    "board": "e6f4e6d687eb504cf8ea57cc24e5691e3c74c2637a2a95107ad34213c0a3b672",
    "v02": "0aedccca9bbaf374b6119b805aea76111d8ca011813d404d8f809167b6d18448",
    "v031": "6647a0abd4a105a9c0fa8aff0d5621e3da4d863cec0bec47671dd83c3f95248d",
    "v035": "0bb26d8848b2dc358c695de37ca7779ad016c5edfdec5b49e1207fed8d931193",
    "v037": "b06f8bd417bc07fd7f63af3d793a448385debf7db27be9416c179629004bcaf7",
}


def load_log(name):
    need(name in PINS, "unknown log")
    path = HERE / (
        "development/idle02/continuous.npz"
        if name == "v037"
        else "chain/" + name + ".npz"
    )
    need(digest(path) == PINS[name], "archive changed")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def data():
    d = load_log("board")
    check(d)
    return d


def prepare(d):
    names = ["D04 left", "D05 right", "D06 left", "D07 right"]
    steps = []
    for t, u in zip(d["board_ns"], d["u"], strict=True):
        i = int(d["edges_ns"][:, 0].searchsorted(t, side="right")) - 1
        name = (
            "ready"
            if i < 0
            else names[i] + (" / release" if t >= d["edges_ns"][i, 1] else "")
        )
        steps.append((name, "walk", u.copy()))
    return steps, real.observed_initial(d)


def compare_log(v, name):
    r = load_log(name)
    return set(v) == set(r) and all(
        np.array_equal(v[k], r[k]) for k in v if k != "label"
    )


def replay(name, display=None):
    d = data()
    steps, initial = prepare(d)
    v = simulate(steps, initial, display, controller=MODELS[name]())
    n = len(v["yaw"])
    status = dict(
        version=name,
        frames=n,
        complete=n == len(steps),
        hardware_output=False,
        training_samples=0,
    )
    if status["complete"]:
        need(compare_log(v, name), "physical trajectory changed")
        y = real.yaw(d["imu"][:, 6:10])
        e = np.degrees((v["yaw"] - v["yaw"][0]) - (y - y[0]))
        status.update(
            exact=True,
            yaw_rmse_deg=round(rms(e), 4),
            last_half_bias_deg=round(float(np.median(e[-25:])), 4),
            clips=int(v["saturation"][-1].sum()),
        )
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="v037")
    parser.add_argument(
        "--view", action="store_true", help="show the live local simulation"
    )
    args = parser.parse_args()
    context = nullcontext()
    if args.view:
        from core_v01.viewer import Display

        context = Display()
    with context as viewer:
        print(json.dumps(replay(args.model, viewer)))
