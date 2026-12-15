"""Offline D diagnostic. At sequence i use periods that have already ended at i."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from s2r_sentinel.camera_phase import COUNT, NODES, require


def residual_fit(d, periods, i, lag):
    require(0 <= lag <= 32 and min(i) >= 33 and max(i) < len(d), 'illegal lag')
    return d[i] - (periods[i-lag] if lag else 0)


def run(path):
    with (path/'逐帧.csv').open(encoding="utf-8") as file:
        frames = list(csv.DictReader(file))
    report = {}
    train = np.arange(33, 4473)
    main = np.arange(4473, 5049)
    for cam in NODES:
        data = [row for row in frames if row['camera'] == cam]
        require([int(row['sequence']) for row in data] == list(range(COUNT)), 'order')
        require([i for i,row in enumerate(data) if row['region']=='main'] == list(main), 'scope')
        d = np.array([int(row['delay_ns']) for row in data])
        p = np.array([int(row['next_period_ns']) for row in data[:-1]])
        models = []
        for j in range(33):
            r = residual_fit(d,p,train,j)
            b = np.median(r)
            models.append((float(np.mean(abs(r-b))), j, float(b)))
        scores = []
        for error, j, bias in sorted(set([models[0], models[1], min(models)]),key=lambda x:x[1]):
            ae = abs(residual_fit(d,p,main,j) - bias) / 1e6
            scores.append(dict(lag=j,bias_ns=bias,fit_mae_ms=round(error/1e6,6),
                               main_mae_ms=round(ae.mean(),6),main_p95_ms=round(np.percentile(ae,95),6),
                               main_within_1ms=int(sum(ae<=1))))
        report[cam] = dict(negative_at_long=int(sum((p>102e6)&(d[:-1]<p))),
                           fit_n=len(train),main_n=len(main),models=scores)
    with (path/'历史周期对照.json').open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    run(parser.parse_args().path)
