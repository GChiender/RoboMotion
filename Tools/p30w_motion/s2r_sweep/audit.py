"""Replay every observation and motion tick, plus a full-path test of corridor separation."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sys
from s2r_passage import measure, audit as base,pipeline
from s2r_async.ground_score import yaw
from . import study,envelope
from .study import require,sha,load
from .layout import HOME,X
save=base.save


def truth(c,age):
    if not c['speed']:return measure.classic(c,age)
    elapsed=(np.asarray(age)-c['start'])/1000
    moved=elapsed*c['speed']
    return np.full(elapsed.shape,X),5.6+(moved-2)*c['side'],(elapsed>=0)&(elapsed<=4/c['speed'])&c['target']


def admit(usable,swept,mm,heading,static):
    return bool(usable and swept and 0<=mm<=80. and abs(heading)<=5. and static>=.67)


def score(args):
    root,cfg,model,key,receipt=args
    s,k,arm=key
    with patch.object(measure,'truth',truth):
        groups=base.one(args)
    row,=groups[0]
    require(row['site']==s and row['kind']==k,'audit identity')
    path=root.parent/row['source']
    require(sha(path)==row['trace'],'audit trace')
    with np.load(path) as z:
        q=np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
        gates=z['observations']
        require(len(q)==len(gates)+1 and len(gates)*20==row['end_ms'],'full time')
        require(np.isfinite(z['torques']).all(),'torques')
    log=load(path.with_name('review.json'))
    require(log['tasks'][-1][1]==HOME and abs(log['tasks'][-1][2])<1.e-8,'return orientation')
    mm=1000.*float(np.linalg.norm(q[-1,:2]-HOME))
    deg=float(np.rad2deg(yaw(q[-1])))
    require(abs(mm-row['home_mm'])<1.e-7,'home')
    swept=envelope.sweep(q,x=X,low=3.6,high=7.6)
    contact=envelope.static_clearance(q,cfg['maps'][s],radius=.67)
    closest=contact['distance_m']
    issue=swept['first_ms']
    windows=swept['windows_ms']
    row.update(heading_deg=deg,docked=int(abs(deg)<=5 and mm<=80),swept=int(swept['clear']),
        sweep_ms=sum(b-a for a,b in windows),sweep_n=len(windows),first_sweep=issue,
        witness_ms=swept['witness_ms'],witness_y=swept['witness_y'],margin_m=swept['margin_m'],
        fixed_m=closest,body_m=contact['box_m'],edge_m=contact['edge_m'],
        chosen=int(admit(row['usable'],swept['clear'],mm,deg,closest)),plan=cfg['layout'])
    # Keep intervals separately in string form since the no-intersection group can be empty.
    row['windows']=str(windows)
    return groups


def run(root,out,wide,n):
    cfg,model=study.design(wide)
    with patch.object(pipeline,'one',score),patch.object(pipeline.study,'design',lambda:(cfg,model)):
        pipeline.collect(root,out,n)


if __name__=='__main__':
    require(sys.argv[3] in ('standard','buffer'),'type')
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='buffer',int(sys.argv[4]))
