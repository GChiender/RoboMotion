"""Read-only camera simulator, using image predictions frozen before replay."""
from bisect import bisect_left
import json
import math
from pathlib import Path

MIN_CONFIDENCE = 0.35
MAX_VIEW_GAP_DEG = 4.5


def wrap(deg):
    return (deg+180.)%360.-180.


class ReplayCamera:
    """Select a recorded frame by simulated pose, never use that pose as perception.

    Positive yaw is left. Direction selects between left and right held-out recordings.
    A stationary camera reuses the last sweep direction. Observations can repeat or
    skip frames; the caller owns the simulated clock and exposure rate.
    """
    def __init__(self, out_dir, camera='video2'):
        self.camera = camera
        self.last_direction = 1
        self._sweeps = {1: [], -1: []}
        with (Path(out_dir)/'observations.jsonl').open() as f:
            for line in f:
                row = json.loads(line)
                if row["camera"] != camera:
                    continue
                direction = {"05_CCW":1, "06_CW":-1}[row["turn"]]
                # Only the simulator's rendering index may read the IMU label.
                orientation = wrap(float(row.pop("orientation_deg")))
                if not math.isfinite(orientation):
                    raise ValueError("invalid replay orientation")
                self._sweeps[direction].append((orientation,row))
        self._angles = {}
        for direction, points in self._sweeps.items():
            if not points:
                raise ValueError("missing held-out views for "+camera)
            points.sort(key=lambda item:item[0])
            self._angles[direction]=[a for a,_ in points]

    def _frame(self, yaw_deg, direction):
        if direction:
            self.last_direction = 1 if direction>0 else -1
        points = self._sweeps[self.last_direction]
        a = wrap(yaw_deg)
        idx=bisect_left(self._angles[self.last_direction],a)
        candidates=(points[idx-1], points[idx%len(points)])
        pose,row = min(candidates,key=lambda p:abs(wrap(p[0]-a)))
        return row if abs(wrap(pose-a))<=MAX_VIEW_GAP_DEG else None

    def observe(self, yaw_deg, target_deg, direction=1):
        blank = dict(camera=self.camera,valid=False,error_deg=None,estimate_deg=None,
                     confidence=0.,frame_id=None,sequence=None,observed_board_ns=None,
                     reason="missing_view")
        if not all(map(math.isfinite,(yaw_deg,target_deg,direction))):
            return {**blank,"reason":"invalid_input"}
        row=self._frame(float(yaw_deg),float(direction))
        if row is None:
            return blank
        frame={k:row[k] for k in ("frame_id","camera","sequence","observed_board_ns")}
        score = float(row["confidence"])
        estimate = row["estimate_deg"]
        if (not row["valid"] or estimate is None or not math.isfinite(estimate)
                or not MIN_CONFIDENCE<=score<=1):
            return {**blank,**frame,"reason":row["reason"] if not row["valid"] else "low_confidence"}
        return dict(**frame,valid=True,confidence=score,error_deg=wrap(float(target_deg)-estimate),
                    estimate_deg=estimate,reason="ok")
