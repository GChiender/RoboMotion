from pathlib import Path
import numpy as np, cv2, json, hashlib
cv2.setNumThreads(1)
p=Path(__file__).resolve().parents[2]/'P30W_can3_相机_20261210T055907Z/采集_20261209_223702/video'
summary=json.loads((p/'summary.json').read_text())
result={}
for dev in ['video0','video2']:
    seen=set()
    times=[]
    for idx in sorted((p/dev).glob('*.jsonl')):
        with idx.with_suffix('.mjpg').open('rb') as f:
            for line in idx.open():
                wall,mono,off,n=json.loads(line)
                assert f.tell()==off
                frame=f.read(n)
                assert len(frame)==n and frame[:2]==b'\xff\xd8' and frame[-2:]==b'\xff\xd9'
                rgb=cv2.imdecode(np.frombuffer(frame,np.uint8),cv2.IMREAD_COLOR)
                assert rgb.shape==(720,1280,3)
                seen.add(hashlib.sha256(frame).hexdigest())
                times.append((wall,mono))
                if len(times)==100: Path(dev+'_100.jpg').write_bytes(frame)
            assert not f.read(1)
    assert len(times)==summary[dev]['frames']
    delta=np.diff(np.array(times)[:,1])/1e6
    assert min(delta)>0
    result[dev]=dict(decoded=len(times),unique_jpeg=len(seen),max_gap_ms=max(delta),p50_gap_ms=np.median(delta),first=times[0][0],last=times[-1][0],fps=1000./delta.mean())
Path('双相机核验.json').write_text(json.dumps(result,indent=2))
print(result)
