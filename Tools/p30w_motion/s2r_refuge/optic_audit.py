"""Recompute camera motion and test an alternative timestamp model, offline only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .optic_source import EVENTS, CAMS, require, read
from .optic_math import compare, corrections, integrate

GRID=np.arange(-20,41)
PRIMARY=21


def write(path,rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(d,period):
    history,idx,imu=d["history"],d["idx"],d["integral"]
    raw=np.diff(history[1,idx])*1e-6
    t=d["t"]
    score={}
    err=0.
    shifts={}
    curves={}
    for window in (0,11,21,41):
        adjust=np.zeros(len(t)) if not window else corrections(
            history[0],history[1],idx,period,window,history[4])
        shifts[window]=adjust
        adjusted=t+adjust
        a,b=adjusted[:-1],adjusted[1:]
        ok=np.isfinite(a+b)
        pred=np.full((len(a),3),np.nan)
        pred[ok]=np.degrees(imu(a[ok]+11,b[ok]+11))
        independent=integrate(d["g"],d["w"],a[ok]+11,b[ok]+11)
        err=max(err,float(np.max(abs(pred[ok]-independent),initial=0.)))
        score[window]=pred
        if window in (0,PRIMARY):
            z=np.full((len(a),len(GRID)),np.nan)
            starts=(a[ok,None]+GRID).ravel()
            ends=(b[ok,None]+GRID).ravel()
            z[ok]=np.degrees(imu(starts,ends))[:,2].reshape((-1,len(GRID)))
            curves[window]=z
    rows=[]
    for j,seq in enumerate(d["seq"][1:]):
        ob=d["z"][j]
        good=bool(np.isfinite(ob).all())
        ref=score[0][j]
        direction="positive" if ref[2]>=3 else "negative" if ref[2]<=-3 else "low"
        row=dict(event=d["event"],camera=d["cam"],seq=int(seq),points=d["points"][j],
                 driver_ms=round(raw[j],6),long=int(raw[j]>102),direction=direction,
                 status=("missing_track" if not good else
                         "ok" if np.isfinite(score[PRIMARY][j]).all() else "missing_clock"))
        for which,off in (("start",j),("end",j+1)):
            row[which+"_change_ms"]=float(shifts[PRIMARY][off]) if np.isfinite(shifts[PRIMARY][off]) else None
        for label,data in (("image",ob),("raw",ref),("smooth",score[PRIMARY][j])):
            for axis,x in zip("xyz",data):
                row[label+"_"+axis]=float(x) if np.isfinite(x) else None
        for n in (11,41):
            val=score[n][j,2]
            row[f"alt{n}_z"]=float(val) if np.isfinite(val) else None
        rows.append(row)
    return rows,err,curves


def aggregate(rows,curves):
    scores,scans=[],[]
    for event in (*EVENTS,"C"):
        for cam in (*CAMS,"both"):
            ix=[j for j,r in enumerate(rows) if r["event"].startswith(event)
                and cam in ("both",r["camera"]) and r["status"]=="ok"]
            ids=dict(all=ix)
            if event in ("D1","D2","C"):
                ids.update(long=[i for i in ix if rows[i]["long"]],
                           ordinary=[i for i in ix if not rows[i]["long"]])
                for val in ("positive","negative","low"):
                    ids[val]=[i for i in ix if rows[i]["direction"]==val]
            for part,sel in ids.items():
                if not sel:
                    continue
                for width,axis in ((21,'z'),(21,'x'),(21,'y'),(11,'z'),(41,'z')):
                    if part!="all" and (width!=21 or axis!="z"):
                        continue
                    column=("smooth" if width==21 else f"alt{width}")+"_"+axis
                    both=[i for i in sel if rows[i][column] is not None]
                    if not both:
                        continue
                    def series(k):
                        return np.asarray([rows[i][k] for i in both])
                    metric=compare(series("image_"+axis),series("raw_"+axis),series(column))
                    scores.append(dict(event=event,camera=cam,part=part,axis=axis,
                                       width=width,**metric))
            if event not in ("D1","D2","C"):
                continue
            for method in (0,PRIMARY):
                errors=np.array([rows[i]["image_z"] for i in ix])[:,None]-curves[method][ix,:]
                rms=np.sqrt(np.mean(errors**2,axis=0))
                for delay,value in zip(GRID,rms):
                    scans.append(dict(event=event,camera=cam,width=method,n=len(ix),
                                      shift_ms=int(delay),rmse=float(value)))
    return scores,scans


def run(out):
    windows,proof=read()
    records=[]
    worst=0.
    scans={0:[],PRIMARY:[]}
    for d in windows:
        rows,error,curves=replay(d,proof["period_ms"])
        worst=max(worst,error)
        records.extend(rows)
        for key in scans:
            scans[key].append(curves[key])
    require(worst<1e-8,"integral cross-check")
    scores,grid=aggregate(records,{k:np.vstack(v) for k,v in scans.items()})
    tests=[r for r in scores if r["event"] in ("D2","C") and r["axis"]=="z"
           and r["part"]=="all" and r["width"]==PRIMARY]
    proof.update(max_check_deg=worst,intervals=len(records),
        missing_track=sum(r["status"]=="missing_track" for r in records),
        missing_clock=sum(r["status"]=="missing_clock" for r in records),
        candidate=bool(len(tests)==6 and all(t["raw_rmse"]>t["smooth_rmse"] for t in tests)))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("逐帧",records),("误差",scores),("时移",grid)):
        write(out/(name+".csv"),rows)
    with (out/"依据.json").open("x",encoding="utf-8") as f:
        json.dump(proof,f,sort_keys=True,ensure_ascii=False,indent=2)
        f.write("\n")
    for t in tests:
        print(t["event"],t["camera"],t["n"],t["raw_rmse"],t["smooth_rmse"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
