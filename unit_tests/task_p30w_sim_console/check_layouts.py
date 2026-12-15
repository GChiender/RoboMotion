"""Create fresh worlds for each scene, step once and confirm that paused export aligns."""

from p30w_console.sim import Simulator, catalog
from time import sleep, monotonic
import math


def wait(sim, ms):
    limit = monotonic() + 8
    while monotonic() < limit:
        s = sim.state()
        if s["status"] == "error":
            raise RuntimeError(s["result"])
        if s["status"] == "paused" and s["frame"]["ms"] == ms:
            return s
        sleep(0.01)
    raise TimeoutError(sim.site)


sim = Simulator()
try:
    data = catalog()
    for n, scene in enumerate(data["sites"]):
        case = list(data["cases"])[n % 8]
        i = sim.command(
            "reset", sim.generation, site=scene["site"], case=case, mode="auto"
        )
        s = wait(sim, 0)
        assert (
            len(s["frame"]["body"]) == 17
            and math.dist(scene["start"], s["frame"]["xyz"][:2]) < 0.1
        )
        sim.command("step", i)
        s = wait(sim, 20)
        f = s["frame"]
        head, record = list(sim.export(i))
        row = dict(zip(head, record, strict=True))
        assert len(head) == 154 and row["site"] == s["site"] and row["case"] == case
        assert row["cmd_ms"] == 0 and row["state_ms"] == 20 and len(f["v"]) == 16
        for k, side in enumerate(("FL", "FR", "RL", "RR")):
            for j, axis in enumerate(("hip", "thigh", "calf", "wheel")):
                prefix = side + "_" + axis + "_"
                idx = j * 4 + k
                assert (
                    row[prefix + "q"] == f["q"][idx]
                    and row[prefix + "dq"] == f["v"][idx]
                )
                for c, col in enumerate(
                    ("target_q", "target_dq", "ff", "kp", "kd", "limit")
                ):
                    assert row[prefix + col] == f["mit"][idx][c]
        print(s["site"], case, "PASS", flush=True)
finally:
    sim.close()
