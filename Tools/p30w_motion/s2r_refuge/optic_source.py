"""Verify D1 calibration, optical tracks and unmodified IMU against both archives."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from s2r_reserve import cam_source as src, cam_fit
from s2r_reserve.cam_eval import inverse
from s2r_reserve.cam_math import Integral
from s2r_reserve.cam_source import sha, require, OLD, V

LENS = V/"横穿余量01/cam"
HISTORY = OLD/"双路时标.npz"
PLAN = Path(__file__).resolve().parents[3]/"unit_tests/task_p30w_s2r_refuge/optic/plan.md"
EVENTS = src.TRAIN + src.TEST
CAMS = src.CAMS
PINS = {
    PLAN: "e27d371f19e9205c879f2ed01c709e721a9621b2740cc10d017d035d630a91a7",
    HISTORY: "6b070da4249a3130ba242ec32de4c12527bee5683d29df17b354fe467f7b5369",
    LENS/"冻结.json": "0485d0cb704fe0f47171212f92b069853b7c3c878588111fa76377231541cadf",
    LENS/"开发/逐帧.csv": "4d1728525721f3145340944818fb03aeebd8d954d29a9ca832e671c7c40f2543",
    LENS/"复验/逐帧.csv": "5cec6270986df5c58a07ea9e857cd65425532f2b9747100068c7b3add1255628",
    LENS/"开发/角点.npz": "eb229c78f3c7166a0c07ba38b44b42c75ed40a67170e412babe0a8af40e18879",
    LENS/"复验/角点.npz": "56effc54e20062c779d40907f694b555f8f809a3ce5ac38ddd9b8e65222f3eef",
    **{OLD/k:v for k,v in src.SOURCES.items()}
}


def frequency(clocks):
    means=[]
    for side in ("rear","front"):
        seq,mono=clocks["D1"+side][:2,1:4401]
        require(np.array_equal(seq,np.arange(1,4401)) and np.all(
            (np.diff(mono)>90e6)&(np.diff(mono)<110e6)), "cadence training")
        means.append((mono[-1]-mono[0])/(1e6*(len(mono)-1)))
    return float(np.mean(means))


def observations(event,cam,bundle,model,gyro,history,ref):
    frames,tracks=bundle
    seq=np.array([int(x["seq"]) for x in frames])
    idx=np.searchsorted(history[0],seq)
    board=np.array([int(x["board_ns"]) for x in frames])
    require(np.array_equal(seq,history[0,idx]) and np.all(np.diff(seq)==1)
            and np.array_equal(board,history[3,idx]), "timestamps")
    for i,r in enumerate(frames):
        m=src.segment(event[0],cam,int(r["segment"]))[int(r["idx"])]
        require(m["epoch"]==1 and m["v4l2_flags"]==0x12001 and
                m["v4l2_mono_ns"]==history[1,idx[i]], "flags or driver clock")
    key=event+cam
    folder="开发" if event=="D1" else "复验"
    with np.load(LENS/folder/"角点.npz",allow_pickle=False) as prior:
        require(np.array_equal(tracks,prior[key]), "unmatched optical tracks")
    lines=[x for x in gyro if x["event"]==event]
    origin=lines[0]["board_ns"]
    g=np.array([x["board_ns"]-origin for x in lines])*1e-6
    w=np.array([[x["wx"],x["wy"],x["wz"]] for x in lines])
    integral=Integral(g,w)
    t=(board-origin)*1e-6
    z=np.full((len(t)-1,3),np.nan)
    points=[]
    for i,duration in enumerate(np.diff(t)):
        row=ref[event,cam,int(seq[i+1])]
        features=tracks[tracks[:,0]==i]
        points.append(len(features))
        require(len(features)==int(row["points"]), "count")
        try:
            z[i]=np.degrees(inverse(features[:,1:3],features[:,3:],cam,model,duration))
        except ValueError as err:
            require(str(err) in ("few","degenerate") and row["valid"]=="0","missing")
        else:
            require(row["valid"]=="1" and np.allclose(z[i],
                    [float(row[a+"_deg"]) for a in "xyz"],rtol=0,atol=1e-9),"inverse")
    check=np.degrees(integral(t[:-1]+11,t[1:]+11))[:,2]
    require(np.allclose(check,[float(ref[event,cam,int(j)]["locked_z"]) for j in seq[1:]],
                        rtol=0,atol=1e-8),"gyro replay")
    return dict(event=event,cam=cam,seq=seq,idx=idx,z=z,points=points,t=t,
                g=g,w=w,integral=integral,history=history)


def read():
    for p,h in PINS.items():
        require(sha(p)==h,"pinned source "+p.name)
    model=cam_fit.locked(LENS)
    rows=src.load(OLD/"原帧.csv")
    frozen={(r["event"],r["camera"],int(r["seq"])):r
            for folder in ("开发","复验") for r in src.load(LENS/folder/"逐帧.csv")
            if r["method"]=="clock" and r["region"]=="all"}
    require(len({r["sha256"] for r in rows})==len(rows)==1433 and len(frozen)==1413,
            "trial inventory")
    clocks={}
    with np.load(HISTORY,allow_pickle=False) as archive:
        for k in ("D1front","D1rear","C1front","C1rear"):
            clocks[k]=archive[k]
    period=frequency(clocks)
    jobs=[(e,c,[r for r in rows if r["camera"]==c and r["event"]==e])
          for e in EVENTS for c in CAMS]
    with ThreadPoolExecutor(3) as pool:
        raw=pool.submit(src.gyro,EVENTS)
        result=list(pool.map(src.observe,jobs))
        gyro=raw.result()
    data=[]
    for (e,c,frames),(name,tracks,meta) in zip(jobs,result):
        require(e+c==name and len(frames)==len(meta)+1,"window")
        history=clocks[e[0]+("1rear" if c=="video0" else "1front")]
        data.append(observations(e,c,(frames,tracks),model[c,"clock"],gyro,history,frozen))
    proof={str(p.relative_to(V)) if p!=PLAN else "plan.md":h for p,h in PINS.items()}
    return data,dict(raw_unique_jpegs=len(rows),raw_imu=len(gyro),period_ms=period,
                     points=sum(len(track) for _,track,_ in result),sha256=proof)
