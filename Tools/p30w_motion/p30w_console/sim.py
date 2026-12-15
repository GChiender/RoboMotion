"""Run one real-time or single-step MuJoCo world, isolated from all robot adapters."""

import threading
import time
import math
import traceback
from tempfile import TemporaryDirectory
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
from s2r_legspeed import sight_patrol as sight
from .control import Gate, RATES, SPEEDS, LINEAR, ANGULAR, OTHER_MAX
from .radius import Turns

WORK = Path.home() / "Workspace/RoboDog"
MODEL = (
    WORK
    / "实验/P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3"
)
MESH = MODEL / "data/meshes/meshes_simplify"
D = sight.patrol.dispatch
CASES = dict(
    zip(
        sight.CASES,
        (
            "常规巡检",
            "低矮障碍",
            "主视角漏检",
            "侧视缺帧 · 有障",
            "侧视缺帧 · 净空",
            "侧视盲区",
            "侧视过期",
            "多路首帧漏检",
        ),
        strict=True,
    )
)


@lru_cache
def library():
    return {e["site"]: (e, r) for e, r in sight.inputs("all", "clear")}


def valid(site, case, mode):
    return (
        all(isinstance(k, str) for k in [site, case, mode])
        and site in library()
        and case in CASES
        and (mode == "auto" or (mode == "manual" and case == "clear"))
    )


@lru_cache
def catalog():
    meshes = {}
    for link in ET.parse(MODEL / "p30w_c0_hw0d3.urdf").findall("link"):
        vis = link.find("visual")
        if vis is None:
            continue
        mesh = vis.find("geometry/mesh")
        if any(
            float(v) for a in ("xyz", "rpy") for v in vis.find("origin").get(a).split()
        ):
            raise ValueError("mesh transform")
        path = Path(mesh.get("filename")).name
        if not (MESH / path).is_file():
            raise FileNotFoundError(path)
        meshes[link.get("name")] = dict(
            path=path, scale=list(map(float, mesh.get("scale").split()))
        )
    sites = []
    for site, (event, r) in library().items():
        meta, scene, cfg = r[4]
        plan = cfg["normal"]["result"]
        sites.append(
            dict(
                site=site,
                name=meta["label"],
                **scene,
                **plan,
                obstacle=int(event["solid_ms"]),
                extra=[b[:4] + [0.2] for b in cfg["detour"]["extra"]],
            )
        )
    return dict(
        sites=sorted(sites, key=lambda a: (a["site"][0], int(a["site"][1:]))),
        cases=CASES,
        meshes=meshes,
        rates=RATES,
        speeds=SPEEDS,
        linear=LINEAR,
        otherMax=OTHER_MAX,
        angular=ANGULAR,
    )


class Replaced(Exception):
    pass


def snapshot(rig):
    d = rig.w.data
    y = rig.states[-1]
    w, x, a, z = y[3:7]
    roll = math.atan2(2 * (w * x + a * z), 1 - 2 * (x * x + a * a))
    pitch = math.asin(np.clip(2 * (w * a - z * x), -1, 1))
    return dict(
        ms=rig.ms,
        xyz=y[:3].tolist(),
        angles=np.degrees([roll, pitch, y[-1]]).tolist(),
        vel=y[7:10].tolist(),
        gyro=y[10:13].tolist(),
        q=y[13:29].tolist(),
        v=y[29:45].tolist(),
        cmd=rig.cmd.tolist(),
        mit=rig.mits[-1].tolist(),
        body=np.c_[d.xpos[1:], d.xquat[1:]].round(7).tolist(),
        fault=rig.fault,
        solid=rig.switch is not None,
        still=bool(rig.monitor.stop),
        turn=rig.turns.current if rig.turns else None,
        turns=list(rig.turns.history) if rig.turns else [],
        path=rig.turns.trail() if rig.turns else [],
    )


class Simulator:
    """Only the worker can mutate a plant. A new generation invalidates queued input."""

    def __init__(self, resume_manual=None, manual_site=None):
        self.cv = threading.Condition()
        self.generation = 0
        self.closed = False
        if resume_manual is None:
            self.reset(
                manual_site or "P75", "clear", "manual" if manual_site else "auto"
            )
        else:
            import csv
            from .export import manual_inputs

            with resume_manual.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            site, commands = manual_inputs(rows)
            self.reset(site, "clear", "manual")
            self.resume = (rows, commands)
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def reset(self, site, case, mode):
        if not valid(site, case, mode):
            raise ValueError("selection")
        self.resume = None
        self.site, self.case, self.mode = site, case, mode
        self.generation += 1
        self.gate = Gate()
        self.frame = self.result = None
        self.status = "loading"
        self.task = {}
        self.visits = []

    def state(self):
        with self.cv:
            return dict(
                generation=self.generation,
                mode=self.mode,
                site=self.site,
                case=self.case,
                status=self.status,
                rate=self.gate.rate,
                task=self.task,
                visits=list(self.visits),
                frame=self.frame,
                result=self.result,
            )

    def command(self, op, generation, **args):
        with self.cv:
            if type(generation) is not int or generation != self.generation:
                raise Replaced()
            if op == "reset":
                self.reset(**args)
            else:
                if op in ("drive", "zero") and self.mode != "manual":
                    raise ValueError("not manual")
                if self.status not in ("running", "paused") and op not in (
                    "heartbeat",
                    "pause",
                ):
                    raise Replaced()
                self.gate.update(op, time.monotonic(), **args)
            self.cv.notify_all()
            return self.generation

    def verify(self, n):
        if n != self.generation or self.closed:
            raise Replaced()

    def wait(self, n, rig):
        with self.cv:
            self.verify(n)
            self.frame = snapshot(rig)
            while True:
                self.verify(n)
                now = time.monotonic()
                if self.gate.permit(now):
                    self.status = "running" if self.gate.run else "paused"
                    return self.gate.request(now)
                self.status = "running" if self.gate.run else "paused"
                self.cv.wait(
                    timeout=max(0, self.gate.next - now) if self.gate.run else None
                )

    def execute(self, n, site, case, mode):
        event, r = library()[site]
        session = self

        class Interactive(D.Environment):
            def __init__(self, *args):
                self.turns = Turns() if mode == "manual" else None
                super().__init__(*args)
                session.rig = self
                names = [
                    self.w.model.body(i).name for i in range(1, self.w.model.nbody)
                ]
                if names != list(catalog()["meshes"]):
                    raise ValueError("visual order")

            def sense(self, update=True):
                super().sense(update)
                if self.turns and self.ms > 0:
                    if self.hit:
                        self.turns.finish()
                    else:
                        self.turns.observe(self.actions[-1], self.states[-1])

            def step(self, req=(0.0, 0.0, 0.0), idx=-1):
                if self.ms >= 0:
                    key = session.wait(n, self)
                    if mode == "manual":
                        req = key
                super().step(req, idx)

        if mode == "manual":
            rig = Interactive(site, r[4][1], [], "stable")
            with self.cv:
                self.verify(n)
                resume, self.resume = self.resume, None
            if resume:
                from .export import csv_rows

                rows, commands = resume
                # Restore the simulator's internal history through identical requests.
                # Only skip UI pacing. No state or MIT values are read into the plant.
                for req in commands:
                    self.verify(n)
                    D.Environment.step(rig, req)
                generated = csv_rows(
                    site,
                    case,
                    mode,
                    rig.states[160:],
                    rig.actions[160:],
                    rig.mits[160:],
                )
                for i, (record, actual) in enumerate(zip(rows, generated, strict=True)):
                    if record != list(map(str, actual)):
                        raise ValueError(f"restore mismatch at row {i}")
                del rows, commands, resume
            while rig.ms < 600000:
                rig.step()
            return dict(outcome="limit")
        # Lift existing step and job events without modifying their inputs or files.
        normal_tick = D.Job.tick
        classify = D.gc.classify

        def tick(job, *a, **kw):
            status = normal_tick(job, *a, **kw)
            i = job.events[-1]["cursor"]
            item = job.route[min(i, len(job.route) - 1)]
            with self.cv:
                self.verify(n)
                self.task = dict(
                    index=min(len(job.route), i + 1),
                    total=len(job.route),
                    station=item["station"],
                    skill=item["step"]["skill"],
                    status=status,
                )
            return status

        def read_panel(image):
            reading = classify(image)
            with self.cv:
                self.verify(n)
                self.visits.append(
                    dict(station=self.task["station"], result=reading, ms=self.rig.ms)
                )
            return reading

        with (
            TemporaryDirectory(prefix="p30w-sim-") as tmp,
            patch.object(D, "Environment", Interactive),
            patch.object(D.Job, "tick", tick),
            patch.object(D.gc, "classify", read_panel),
        ):
            folder = Path(tmp)
            (folder / case / "normal").mkdir(parents=True)
            record, brake = sight.one(folder, (dict(event, case=case), r))
            return record

    def worker(self):
        previous = 0
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.generation != previous)
                if self.closed:
                    return
                previous = self.generation
                params = previous, self.site, self.case, self.mode
            self.rig = None
            try:
                res = self.execute(*params)
                status = "finished"
            except Replaced:
                continue
            except Exception as exc:
                if str(exc).startswith("contact "):
                    res = dict(outcome="contact")
                    status = "finished"
                else:
                    traceback.print_exc()
                    status = "error"
                    res = dict(outcome="error", detail=type(exc).__name__)
            with self.cv:
                if self.generation == previous:
                    self.status = status
                    self.result = res
                    if self.rig:
                        self.frame = snapshot(self.rig)

    def export(self, n):
        from .export import csv_rows

        with self.cv:
            self.verify(n)
            if self.status not in ("paused", "finished") or not self.frame:
                raise Replaced()
            steps = self.frame["ms"] // 20
            # A collision may terminate MuJoCo partway through the final tick.
            if self.result and self.result["outcome"] == "contact":
                steps -= 1
            if steps <= 0:
                raise Replaced()
            r = self.rig
            if r.actions[160][0] != 0:
                raise ValueError("warmup")
            return csv_rows(
                self.site,
                self.case,
                self.mode,
                r.states[160 : 161 + steps],
                r.actions[160 : 160 + steps],
                r.mits[160 : 160 + steps],
            )

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.thread.join(timeout=5)
