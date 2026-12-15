"""Leave one of four archived ±60° turns out when predicting its settled IMU heading."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_turn_tail import measure_settled_tail


TRIALS = {
    "原地左转60度_002": "8e80c0b55ddf45b3882288c8300b70e1",
    "原地左转60度_003": "6da1c734e39a480b8968cc161fac42ce",
    "原地右转60度_001": "6fdb2dd9e8a149be8a7057980140ca39",
    "原地右转60度_002": "908d6622e6774f398765d510f25eb062",
}


def observation(trial, run_uuid):
    meta = json.loads((trial / "trial.json").read_bytes())
    target = meta["target"]["relative_yaw_deg"]
    if (meta["run_uuid"] != run_uuid or abs(target) != 60
            or meta["schedule"]["requested_turn_rate_rad_s"] != 0.18):
        raise ValueError(f"Unexpected calibration trial: {trial}")
    sign = math.copysign(1., target)
    commands = [json.loads(line) for line in (trial / "commands.jsonl").read_bytes().splitlines()]
    rates = {row["yaw"] for row in commands if row["event"] == "sent" and row["phase"] == "move"}
    if rates != {sign * 0.18}:
        raise ValueError(f"Inconsistent commanded rates: {trial} {rates}")
    tail = measure_settled_tail(trial, meta, target)
    if tail["status"] != "observed" or not tail.get("sdk_decision"):
        raise ValueError(f"Unverified endpoint or zero decision: {trial} {tail}")
    cut = tail["sdk_decision"]
    gyro = cut["corrected_gyro_rad_s"]
    return dict(trial=trial.name, run_uuid=run_uuid, target_deg=target, sign=sign,
                profile=meta["schedule"].get("control_profile", "standard"),
                sdk_decision_yaw_deg=cut["yaw_deg"], sdk_decision_board_ns=cut["board_ns"],
                sdk_decision_gyro_rad_s=cut["gyro_rad_s"], corrected_gyro_rad_s=gyro,
                directional_speed_deg_s=sign * math.degrees(gyro),
                settled_yaw_deg=tail["measured_yaw_deg"],
                observed_loss_deg=sign * (cut["yaw_deg"] - tail["measured_yaw_deg"]),
                window=tail["window"], source_files=tail["source_files"])


def predictions(test, train):
    same = [r for r in train if r["sign"] == test["sign"]]
    opposite = [r for r in train if r["sign"] != test["sign"]]
    if len(same) != 1 or len(opposite) != 2 or any(r["run_uuid"] == test["run_uuid"] for r in train):
        raise ValueError("Each fold must leave out its endpoint and train on one same and two opposite turns.")
    # Fit loss = seconds * pre-zero directional speed, without an intercept.
    seconds = (sum(r["directional_speed_deg_s"] * r["observed_loss_deg"] for r in train)
               / sum(r["directional_speed_deg_s"] ** 2 for r in train))
    methods = (
        ("same_direction_constant", same, same[0]["observed_loss_deg"]),
        ("opposite_direction_mean", opposite, fmean(r["observed_loss_deg"] for r in opposite)),
        ("other_three_mean", train, fmean(r["observed_loss_deg"] for r in train)),
        ("other_three_median", train, median(r["observed_loss_deg"] for r in train)),
        ("speed_proportional", train, seconds * test["directional_speed_deg_s"]),
    )
    result = {}
    for method, donors, loss in methods:
        prediction = test["sdk_decision_yaw_deg"] - test["sign"] * loss
        result[method] = dict(train_runs=[r["run_uuid"] for r in donors], predicted_loss_deg=loss,
                              predicted_settled_yaw_deg=prediction,
                              signed_error_deg=prediction - test["settled_yaw_deg"])
    result["speed_proportional"]["coefficient_s"] = seconds
    return result


def analyze(session):
    base = session / "自动补录"
    rows = [observation(base / name, uuid) for name, uuid in TRIALS.items()]
    folds = {row["trial"]: predictions(row, [r for r in rows if r["run_uuid"] != row["run_uuid"]])
             for row in rows}
    summaries = {}
    for method in next(iter(folds.values())):
        errors = [fold[method]["signed_error_deg"] for fold in folds.values()]
        summaries[method] = dict(mae_deg=fmean(abs(e) for e in errors),
                                 max_abs_error_deg=max(abs(e) for e in errors),
                                 count_within_one_deg=sum(abs(e) <= 1. for e in errors))
    return dict(session=str(session.resolve()), protocol={
        "endpoint": "Independent median IMU yaw in the final 0.5 s ending 5 s after the action marker.",
        "known_at_prediction": "Signed IMU yaw and bias-corrected gyro at the original SDK zero decision.",
        "loss": "Target sign * (SDK decision yaw - measured settled yaw), in degrees.",
        "signed_error": "Predicted signed settled yaw minus measured signed settled yaw, in degrees; left positive.",
        "tolerance_count": "Endpoint prediction within 1 degree, regardless of error from the ±60 degree target.",
        "speed_fit": "Zero-intercept least squares on the other 3 actions; directional speed in deg/s.",
        "scope": "Four archival calibration sources from one session. Comparing methods is retrospective. "
                 "No unseen session, changed zero timing, intervened control response or URDF dynamics was tested.",
    }, trials=rows, folds=folds, summary=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(analyze(args.session), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
