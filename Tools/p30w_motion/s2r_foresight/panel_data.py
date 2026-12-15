"""Authenticate original offline mission ledgers, per-image RGB and consumptions."""
from pathlib import Path
from unittest.mock import patch
from dataclasses import dataclass
import csv,json
from PIL import Image
from s2r_jointpatrol import station,experiment
from s2r_unseen import agent
from s2r_unseen.rooms import sha,load,require

ROOT=Path(__file__).resolve().parents[3]/'unit_tests'
W=ROOT/'task_p30w_s2r_jointpatrol/main'
Z=ROOT/'task_p30w_s2r_unseen/main/试验'
HELD=ROOT/'task_p30w_s2r_earlystop/panel/正式/观测.csv'
PINS={W/'核验/面板.json':'c30fe4fd7cf2d65cb28d3d64570ea476936f789db45a677aeb3e4349362db356',
      Z/'核验/证据.sha256':'65ebdaf1c535d1230e8b639a5c995fcda1013fce287c88e523644483ab982dd1',
      HELD:'ff6558af687d84f03375f0c54551822fe47ff2ac5ea4bad042e2cd489e0a8eb3'}

@dataclass(frozen=True)
class Shot:
    station:int
    action:str
    seen:int
    used:int|None
    image:Image.Image
    digest:str

def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def cases():
    for p,h in PINS.items():require(sha(p)==h,'input')
    for g in ('面板','空场','单穿','后向'):
        root=W if g=='面板' else Z
        if root==W:
            info=load(W/'核验/面板.json')
            for k,v in info['files'].items():require(sha(W/'核验'/k)==v,'panel')
            require(info['device'] is False and sha(W/g/'回执.json')==info['receipt'] and
                sha(W/g/'设计.json')==info['design'],'design')
            missions,ledger=rows(W/'核验/面板.csv'),rows(W/'核验/面板签收.csv')
        else:missions,ledger=agent.rows(g)
        require(len(missions)==(8 if root==W else 32),'jobs')
        for r in missions:
            p=root/r['source']
            report=p.parent/'review.json'
            require(sha(p)==r['trace'] and sha(report)==r['log'] and r['device']=='0','job')
            doc=load(report)
            with patch.object(station.fixtures,'source',experiment.program):
                votes=station.audit_panel(r,p,doc)
            original=[v for v in ledger if v['site']==r['site']]
            require([agent.stringify(v) for v in votes]==original,'audit')
            times={k['id']:k['ms'] for k in doc['replies'] if k['accepted']}
            images=[]
            for v in votes:
                i=v['station'];t=times.get(v['action'])
                require(t is None or t-v['time_ms']==1400,'changed delay')
                with Image.open(p.parent/f'station{i}.png') as im:
                    images.append(Shot(i,v['action'],v['time_ms'],t,im.copy(),v['image']))
            yield g,r,images,votes
