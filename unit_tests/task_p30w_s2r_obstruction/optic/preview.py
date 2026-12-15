"""Assemble a synthetic contact sheet from the fixed case IDs, requiring bit-exact RGB."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
from PIL import Image
from s2r_obstruction.optic_run import panel, frames, conditions, pose, render, degrade

root = Path(__file__).resolve().parent
with (root/'正式/像素判读.csv').open(encoding='utf-8-sig') as f:
    source = {(r['site'],int(r['case']),r['codec']):r for r in csv.DictReader(f)}
meta,scene,leg = next(panel())
sheet = Image.new('RGB',(192*4,108*3))
for j,(index,codec) in enumerate(((0,'raw'),(1,'raw'),(2,'raw'),(3,'raw'),
                                  (6,'raw'),(7,'raw'),(4,'raw'),(5,'raw'),
                                  (0,'dim65'),(1,'dim65'),(90,'raw'),(91,'raw'))):
    forward,left,angle,signal = list(conditions())[index]
    rgb = render(scene,leg,pose(leg,forward,left,angle),signal)
    if codec=='dim65':
        rgb = degrade(rgb,.38,65)
    anchor = source[(meta['site'],index,codec)]
    if sha256(rgb.tobytes()).hexdigest()!=anchor['sha256']:
        raise ValueError('unmatched preview')
    sheet.paste(Image.fromarray(rgb),(192*(j%4),108*(j//4)))
sheet.save(sys.argv[1])
