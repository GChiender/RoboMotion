"""Count exact repeated, decoded luma frames without exporting any image."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from PIL import Image, __version__, features
from s2r_sentinel.camera_phase import COUNT, SESSION, NODES, PIN, require, rows


def luma(data):
    with Image.open(BytesIO(data), formats=("JPEG",)) as image:
        image.draft("L", image.size)
        require(image.mode == 'L' and image.size == (1280,720), 'unexpected decode')
        return sha256(image.tobytes()).digest()


def run(workspace, out):
    images = workspace / "实验/P30W_运动采集" / SESSION / "同步影像"
    catalog = workspace / "实验/P30W_仿真训练" / SESSION / "视觉/本台图像时序01/frames.jsonl"
    require(sha256(catalog.read_bytes()).hexdigest() == PIN["frames.jsonl"],'catalog')
    counts = dict(pillow=__version__,libjpeg=features.version_codec('jpg'),
                  turbo=features.check('libjpeg_turbo'))
    fingerprint = {}
    for node in NODES:
        values = []
        idx = [x for x in rows(catalog) if x["camera"] == node]
        for i in range(1,10):
            side = images / node / f"{i:07d}.jsonl"
            with side.with_suffix(".mjpg").open('rb') as f:
                for item in rows(side):
                    length = item["length_bytes"]
                    require(0 < length <= 8*1024**2 and item['offset_bytes'] == f.tell(),'offset')
                    data = f.read(length)
                    require(sha256(data).hexdigest() == idx[len(values)]['sha256'],'payload')
                    values.append(luma(data))
                require(not f.read(1), "unindexed tail")
        require(len(values) == COUNT, 'count')
        fingerprint[node] = set(values)
        counts[node] = dict(frames=len(values),unique=len(set(values)),
                            adjacent_repeats=sum(a==b for a,b in zip(values,values[1:])))
    counts['shared_luma'] = len(fingerprint['video0'] & fingerprint['video2'])
    with (out/'亮度.json').open('x') as file:
        json.dump(counts,file,indent=2,sort_keys=True)
        file.write('\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workspace',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    run(a.workspace,a.out)
