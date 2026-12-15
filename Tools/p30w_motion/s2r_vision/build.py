"""Build train-only appearance banks and frozen, measured image outputs for replay."""
from pathlib import Path
import json,gzip,csv,time,hashlib,sys,argparse
import numpy as np
import cv2
from .appearance import ViewBank, describe

CAMERAS = ("video2","video0")
TURNS = ("03_CCW","04_CW","05_CCW","06_CW")
SESSION = "53db074df5474674804aa45eaf3fbfb1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame_table(session, archive):
    metadata=json.loads((session/"session.json").read_text())
    if metadata.get("capture_id") != SESSION or metadata.get("device") != "P30W-C0-HW0D3":
        raise ValueError("unexpected source recording")
    with np.load(archive/"主操作段_原频率.npz",allow_pickle=False) as d:
        t=d['imu_board_ns']
        windows=d["turn_command_board_ns"]
        x,y,z,w=d["imu"][:,6:].T
        angle=np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)))
        angle-=angle[np.searchsorted(t,windows[0,0])]
    if np.any(np.diff(t)<=0):
        raise ValueError("IMU clock reset")
    used=set()
    records=[]
    with gzip.open(archive/'双路逐帧IMU索引.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            label=row['windows'].split('|')[0]
            if label not in TURNS:
                continue
            cam=row['camera']
            idx=int(row['sequence'])
            stamp=int(row['board_unix_ns'])
            start,stop=windows[TURNS.index(label)]
            i=np.searchsorted(t,int(row['imu_board_ns']))
            if (row['status']!='matched' or t[i]!=int(row['imu_board_ns'])
                    or not start<=stamp<stop or abs(stamp-t[i])>3_000_000):
                raise ValueError("index/clock mismatch")
            frame_id=f"{cam}:{idx}"
            if frame_id in used:
                raise ValueError("duplicate camera frame")
            used.add(frame_id)
            records.append(dict(camera=cam,sequence=idx,frame_id=frame_id,observed_board_ns=stamp,
                 orientation_deg=float((angle[i]+180)%360-180),imu_ns=int(t[i]),turn=label,
                 path=row['mjpg_file'],offset=int(row['offset_bytes']),size=int(row['length_bytes'])))
    return records


def jpeg(session, row):
    root=(session/'同步影像').resolve(strict=True)
    file=(root/row['path']).resolve(strict=True)
    if not file.is_relative_to(root) or file.parent.name!=row['camera']:
        raise ValueError("image does not belong to camera")
    with file.open('rb') as f:
        f.seek(row["offset"])
        data=f.read(row["size"])
    if len(data)!=row['size'] or not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("damaged or truncated JPEG")
    return data


def decode(data):
    image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape!=(720,1280,3):
        raise ValueError("unusable camera image")
    return image


def metrics(records):
    valid=[r for r in records if r['valid']]
    errors=np.array([abs((r['estimate_deg']-r['orientation_deg']+180)%360-180) for r in valid])
    result=dict(frames=len(records),valid=len(valid),rejected=len(records)-len(valid))
    for k,q in [('median',50),('p95',95),('max',100)]:
        result[k+'_abs_deg']=float(np.percentile(errors,q)) if len(errors) else None
    return result

def summarize(times):
    return {f"p{q}_ms":float(np.percentile(times,q)) for q in [50,95,100]}


def run(s,a,v):
    import platform
    from . import MIN_CONFIDENCE,MAX_VIEW_GAP_DEG,ReplayCamera
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows=frame_table(s,a)
    if len(rows)!=805:
        raise ValueError("incomplete capture")
    code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")}
    report=dict(capture_id=SESSION,opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),
                trim_range="command_board_ns",cam_names=CAMERAS,engine="normalized scene descriptor",
                min_confidence=MIN_CONFIDENCE,view_gap_deg=MAX_VIEW_GAP_DEG,query_turns=TURNS[2:],
                reference_turns=TURNS[:2],cameras={},code=code,inputs={})
    for name in ("主操作段_原频率.npz","双路逐帧IMU索引.csv.gz"):
        report['inputs'][name]=digest(a/name)
    model={}
    banks={}
    for cam in CAMERAS:
        fit=[r for r in rows if r['camera']==cam and r["turn"] in TURNS[:2]]
        refs=[]
        for rec in fit:
            data=jpeg(s,rec)
            refs.append((decode(data),rec["orientation_deg"]))
            rec["jpeg_sha256"]=hashlib.sha256(data).hexdigest()
        model[cam]=ViewBank(refs)
        bank=model[cam]
        if len(bank.descriptors)!=len(fit):
            raise ValueError("a reference image lacks features")
        banks[cam+"_descriptors"]=bank.descriptors
        banks[cam+"_orientation_deg"]=bank.labels
        banks[cam+"_frames"]=np.asarray([r["frame_id"] for r in fit])
        report['cameras'][cam]=dict(references=len(fit))
    v.mkdir(parents=True,exist_ok=True)
    with (v/'references.jsonl').open('x') as f:
        for rec in rows:
            if rec['turn'] in TURNS[:2]:
                f.write(json.dumps(rec,sort_keys=True)+"\n")
    with (v/'banks.npz').open("xb") as f:
        np.savez_compressed(f,**banks)
    report['bank_sha256']=digest(v/'banks.npz')
    queries=[]
    for rec in rows:
        if rec['turn'] not in TURNS[2:]:
            continue
        cam=rec['camera']
        raw=jpeg(s,rec)
        start=time.perf_counter_ns()
        image=decode(raw)
        decoded=time.perf_counter_ns()
        prediction=model[cam].recognize(image)
        end=time.perf_counter_ns()
        occurrence=dict(**rec,**prediction,decode_ms=(decoded-start)/1e6,
                        pixel_inference_ms=(end-decoded)/1e6,combined_ms=(end-start)/1e6,
                        jpeg_sha256=hashlib.sha256(raw).hexdigest())
        queries.append(occurrence)
    with (v/'observations.jsonl').open("x") as f:
        for q in queries:
            f.write(json.dumps(q,sort_keys=True,allow_nan=False)+"\n")
    report['observation_sha256']=digest(v/"observations.jsonl")
    for cam in CAMERAS:
        subset=[q for q in queries if q["camera"]==cam]
        result=report["cameras"][cam]
        result.update(metrics(subset))
        for key in ("decode_ms","pixel_inference_ms","combined_ms"):
            result[key]=summarize([q[key] for q in subset])
        result["sweeps"]={}
        camera=ReplayCamera(v,camera=cam)
        for turn,sign in zip(TURNS[2:],(1,-1)):
            hold=[q for q in subset if q['turn']==turn]
            orientation=np.sort([r['orientation_deg'] for r in hold])
            phase=np.diff(np.r_[orientation,orientation[0]+360])
            # A pose sweep measures frame quantisation plus image error separately.
            sweep=[]
            for ang in range(-180,180):
                observed=camera.observe(ang,0,sign)
                sweep.append(dict(**observed,orientation_deg=ang))
            result["sweeps"][turn]=dict(**metrics(hold),max_gap_deg=float(phase.max()),
                render_degrees=metrics(sweep),
                median_frame_ms=float(np.median(np.diff([r['observed_board_ns'] for r in hold]))/1e6))
        print(cam,json.dumps(result),flush=True)
    report["combined"]=metrics(queries)
    with (v/'vision.json').open('x') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('combined',report['combined'])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.session,args.archive,args.output)
