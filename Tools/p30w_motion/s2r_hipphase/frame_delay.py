"""Receiver-relative times only. No subtracting uncalibrated cross-host clocks."""
from pathlib import Path
import csv,hashlib
M=1_000_000
ROOT=Path(__file__).resolve().parents[3]
HOME=ROOT/'unit_tests/task_p30w_s2r_hipphase/frame'
PARENT=ROOT/'unit_tests/task_p30w_s2r_rebound'
PAIR='4690783b93715e3ae40d3c037bb97b67e4ad1c75840417fb8a5e546c7d67e1ff'
def require(value,msg):
    if not value:raise ValueError(msg)
def sha(path):
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dump(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def availability(rear,front,r_imu,f_imu):
    require(all(type(x) is int and x>=0 for x in (rear,front,r_imu,f_imu)),'stamp')
    imu=max(r_imu,f_imu)
    gap=max(rear,front,imu)-imu
    return gap/M,20*((gap+20*M-1)//(20*M))

def delay_rows():
    f=PARENT/'pair/SHA256SUMS';require(sha(f)==PAIR,'parent')
    path=PARENT/'pair/正式/实录窗.csv'
    require(sha(path)+'  '+str(path.relative_to(ROOT)) in f.read_text().splitlines(),'source')
    rows=[]
    for x in read(path):
        if not (x['event'].startswith('D') and x['n']=='10'):continue
        rear,front,r_imu,f_imu=(int(x[k]) for k in ('rear_host','front_host','rear_imu','front_imu'))
        available=max(rear,front,r_imu,f_imu)
        require(available==int(x['ready_host']),'reception')
        delay,grid=availability(rear,front,r_imu,f_imu)
        rows.append(dict(index=len(rows),event=x['event'],rear_seq=int(x['rear_seq']),front_seq=int(x['front_seq']),
            ready_ms=delay,delay20_ms=grid,residual_deg=float(x['mean']),strict=int(x['strict']),separate=int(x['separate']),
            rear_delay_ms=(rear-r_imu)/M,front_delay_ms=(front-f_imu)/M,alignment_ms=(available-max(rear,front))/M,
            rear_host_ns=rear,front_host_ns=front,rear_imu_ns=r_imu,front_imu_ns=f_imu,available_ns=available,
            rear_end_ns=x['rear_end'],front_end_ns=x['front_end'],rear_deg=x['rear'],front_deg=x['front']))
    require(len(rows)==296 and sum(r['separate'] for r in rows)==34,'count')
    return rows
