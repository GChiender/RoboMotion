"""Offline timing audit. No interpolation across gaps. No stream is used to arm motion."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from array import array
import numpy as np

NS, MS = 1_000_000_000, 1_000_000
out = Path(sys.argv[1]).resolve()
root = out.parents[3]
A,B,C = [root/f"步控_{s}" for s in ("20261211T092739_087264209Z", "20261212T020144_818778464Z",
                                  "20261212T022002_376950376Z")]
src = C/"定向遥测实录"
topics = ["latentos/imu","latentos/joint_state","latentos/joint_command_mit"]
hashes = {}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576), b""):
            h.update(block)
    hashes[str(path)] = h.hexdigest()


def read(paths, sample=None):
    keys = {b'"'+k.encode()+b'"':k for k in topics}
    data = {k:array("q") for k in topics}
    for path in paths:
        digest(path)
        with gzip.open(path,"rb") as f:
            for line in f:
                _,mono,topic,pay = line.split(b",",3)
                if topic not in keys:
                    continue
                key = keys[topic]
                if pay[:9]!=b'"4c4f4344':
                    raise ValueError("unexpected payload")
                stamp = int.from_bytes(bytes.fromhex(pay[35:51].decode()),"little",signed=True)
                data[key].append(stamp)
                if sample is not None and sample[0]<=stamp<=sample[1]:
                    payload = bytes.fromhex(json.loads(line)[3])
                    sample[2][key].append((stamp,hashlib.sha256(payload).hexdigest()))
    return {k:np.asarray(v) for k,v in data.items()}


def event_indices(t):
    d = np.diff(t)
    # Inspect all >4 / >10 ms gaps separately. This common 15-35 ms range describes
    # only the cluster of short events we wish to check for recurrence.
    return np.flatnonzero((d>=15*MS)&(d<=35*MS))


def evaluate(times, period):
    if len(times)<2:
        return None
    deltas = np.diff(times)
    residual = deltas - period
    return dict(pairs=len(deltas), within_50ms=int(np.sum(abs(residual)<=50*MS)),
                median_period_s=float(np.median(deltas)/NS),
                max_error_ms=float(np.max(abs(residual))/MS),
                residual_ms=(residual/MS).round(6).tolist())


def batch(t,idx):
    dt = np.diff(t)
    k = event_indices(t)
    return dict(samples=len(t),span_s=float((t[-1]-t[0])/NS),
                regressions=int(np.sum(dt<=0)),threshold_ms=[10,4,4][idx],
                above_threshold=int(np.sum(dt>[10,4,4][idx]*MS)),
                short_cluster=len(k),short_gap_ms=np.percentile(dt[k]/MS,[0,50,100]).tolist() if len(k) else [],
                other_below_100ms=int(np.sum((dt>[10,4,4][idx]*MS)&(dt<100*MS))-len(k)),
                at_least_100ms=int(np.sum(dt>=100*MS)))


def analysis():
    binfile = src/"接收边沿.bin"
    for p in (binfile,src/"session.json",src/"capture.json",src/"接收.py",C/"定向遥测/board_tap.c",Path(__file__)):
        digest(p)
    meta=json.loads((src/"session.json").read_bytes())
    cap=json.loads((src/"capture.json").read_bytes())
    if meta["topic_order"]!=topics or meta["edge_struct"]!="<BQQQQQQ":
        raise ValueError("edge schema")
    edge=np.memmap(binfile,dtype="u1,<u8,<u8,<u8,<u8,<u8,<u8",mode="r")
    periods={}
    sections={}
    streams={}
    for idx,topic in enumerate(topics):
        r=edge[edge["f0"]==idx]
        if len(r)!=cap["frames"][topic]:
            raise ValueError("edge count")
        t=r["f2"].astype("i8")
        cb=r["f3"].astype("i8")
        seq=r["f1"].astype("i8")
        cuts=np.flatnonzero((np.diff(seq)<=0)|(np.diff(cb)<=0))+1
        runs=np.split(np.arange(len(r)),cuts)
        if len(runs)!=3:
            raise ValueError("changed capture epochs")
        first=t[runs[0]]
        # Only the first subscription epoch estimates the period.
        train=np.diff(first[event_indices(first)])
        period=int(np.median(train))
        periods[topic]=period
        records=[]
        for n,g in enumerate(runs):
            a=t[g]; k=event_indices(a); seqdelta=np.diff(seq[g])
            if len(k) and (k[0]==0 or k[-1]+2>=len(a)):
                raise ValueError("incomplete event")
            ev=a[k]
            d=batch(a,idx)
            d.update(epoch=n+1,mode=("estimate","retrospective_check","after_restart")[n],
                     callback_out_of_order=int(np.sum(np.diff(cb[g])<=0)),
                     sequence_breaks=int(np.sum(seqdelta!=1)),
                     after_first_event=evaluate(ev,period),
                     first_board_ns=int(a[0]),last_board_ns=int(a[-1]),
                     event_ns=ev.tolist(),interval_frames=np.diff(k).tolist(),
                     consecutive_seq=int(np.sum(seqdelta[k]==1)),
                     post_interval_lt_1ms=int(np.sum(np.diff(a)[k+1]<MS)),
                     preceding_callback_gap_gt_10ms=int(np.sum(np.diff(cb[g])[k-1]>10*MS)))
            records.append(d)
            if n==1:
                streams[topic]=ev
        sections[topic]=dict(total=batch(t,idx),period_ns=period,epochs=records)
    sync=(streams[topics[0]]-streams[topics[1]])/MS
    inputs=out.parent/"输入"
    digest(inputs/"C.npz")
    with np.load(inputs/"C.npz",allow_pickle=False) as archive:
        w=dict(archive)
    t=w["raw_target_send_ns"]
    k=int(np.argmax(np.diff(t))); first,last=map(int,t[k:k+2])
    a=first-100*MS; b=first+100*MS
    sels=[]
    for paths in ([C/"raw"/f"{j:06}.jsonl.gz" for j in (325,326)],
                  [src/"raw"/f"{j:06}.jsonl.gz" for j in range(1102,1107)],
                  [C/"姿态试验/命令行起身_20261212T040808Z_64cc06/起身全过程/raw.jsonl.gz"]):
        chosen={key:[] for key in topics}
        read(paths,(a,b,chosen)); sels.append(chosen)
    details={}
    left=np.searchsorted(edge["f6"],w["raw_target_mono_ns"][k])
    near=edge[left-400:left+400]
    for idx,(topic,pref) in enumerate(zip(topics,("raw_imu_","","raw_target_"))):
        r=near[near["f0"]==idx]; r=r[(r['f2']>=a)&(r['f2']<=b)]
        tt=r['f2'].astype('i8')
        if not np.array_equal(tt,[row[0] for row in sels[1][topic]]):
            raise ValueError("binary edge and shard disagree")
        ok=sels[0][topic]==sels[1][topic]==sels[2][topic]
        gap=tt[(tt>first)&(tt<last)]
        details[topic]=dict(payload_matches_all_copies=ok,counts=[len(x[topic]) for x in sels],
             max_board_ms=float(np.max(np.diff(tt))/MS),within_interval=len(gap),
             consecutive_seq=bool(np.all(np.diff(r["f1"])==1)))
        if idx==2:
            j=int(np.searchsorted(tt,first))
            details[topic]["edge_rows"]=[dict(seq=int(r[h][1]),
                stamp_ns=int(r[h][2]),delta_ms=[(int(r[h][f])-int(r[h-1][f]))/MS for f in (2,3,4,6)],
                heart_all_axes=np.unique(w["raw_target"][k+(h-j),:,6]).tolist())
                for h in range(j-2,j+4)]
    ev=streams[topics[2]]
    if first not in ev:
        raise ValueError("not a cluster event")
    target_window=dict(start_ns=first,stop_ns=last,delta_ms=(last-first)/MS,
        prediction_error_ms=(first-int(ev[np.searchsorted(ev,first)-1])-periods[topics[2]])/MS,
        sources=details)
    report=dict(session=meta["capture_id"],per_topic=sections,trigger=target_window,
                imu_state_phase_ms=np.percentile(sync,[0,50,100]).tolist(),
                protocol="15–35 ms signature. Fixed period from C first subscriber epoch medians. "
                "One-step forecast from each last event. Post-hoc test on second subscriber epoch. "
                "Exclude other gaps only from period study, retain full rejection counts. Never predict readiness.",
                independent_archive={})
    print("C checked",flush=True)
    for label,folder in (("A",A),("B",B)):
        raw=read(sorted((folder/"raw").glob("*.jsonl.gz")))
        item={}
        for idx,topic in enumerate(topics):
            ts=raw[topic]
            k=event_indices(ts)
            item[topic]=dict(total=batch(ts,idx),forecast=evaluate(ts[k],periods[topic]),event_ns=ts[k].tolist())
        report["independent_archive"][label]=item
        print(label,"checked",flush=True)
    report.update(sha256=hashes)
    return report


if __name__=="__main__":
    result=analysis()
    (out/"gap_audit.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
