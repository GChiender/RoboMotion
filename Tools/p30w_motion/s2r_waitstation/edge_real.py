"""Historical clips C / D without labels. Pixel controls are synthetic."""
from pathlib import Path
from hashlib import sha256
from itertools import groupby
import csv,sys
from PIL import Image
from s2r_lighting.real_run import read_one,ev
from s2r_scenecam.edge_eval import diagnose
from .edge_guard import guard

ORIGIN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_lighting/real/正式/原帧.csv'
PIN='7119d185a5ed2c4d9ae7b1b9ce93943cced3e69d3a03cf699144aaeba5255ef2'

def check(row):
    x=read_one(row)
    if sha256(x.tobytes()).hexdigest()!=row['rgb_sha256']:raise ValueError('pixels')
    report={k:row[k] for k in ('event','camera','seq','board_ns','sha256')}
    for kind,side in [('orig','')]+ev.ARMS:
        tag='vote' if kind=='orig' else kind+'_'+side
        rgb=x if kind=='orig' else ev.alter(x,kind,side)
        d=diagnose(rgb)
        result=guard(Image.fromarray(rgb),d['raw'])
        if d['vote']!=int(row[tag]) or (result!=d['vote'] and not (d['vote']==0 and result==2)):
            raise ValueError('vote')
        report[tag]=d['vote']
        report[tag+'_new']=result
    return report

def run(dest):
    if sha256(ORIGIN.read_bytes()).hexdigest()!=PIN:raise ValueError('input')
    with ORIGIN.open(encoding='utf-8-sig') as f:
        data=[check(r) for r in csv.DictReader(f)]
    if len({(r['event'],r['camera'],r['seq']) for r in data})!=len(data):raise ValueError('duplicate')
    dest.mkdir()
    with (dest/'历史实录.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(data[0]))
        w.writeheader();w.writerows(data)
    for k in data[0]:
        if k.endswith('_new'):
            print(k,*[sum(r[tag]==0 for r in data) for tag in (k[:-4],k)],flush=True)
    print('MATCH history',len(data),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
