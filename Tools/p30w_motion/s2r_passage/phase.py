"""Fixed world-start intervention for each of the 16 connected layouts."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import study,pipeline
from .study import planner,runs,sha,HERE,require,load
PLAN=HERE.parent/'phase/plan.md'


def design():
    cfg,model=study.design()
    todo=[]
    for site in planner.SITES:
        legs=cfg['closures'][site]['legs']
        if not legs:continue
        direction='minus' if legs[0][0][1]>cfg['home'][1] else 'plus'
        for case in ['clear',direction+'slow',direction+'fast']:
            name='avoid_'+case
            c=cfg['conditions'][name][site]
            if case!='clear':
                c['start']=4600-c['at']
                c['reference']=4600+study.field.LEAD[c['speed']]
            todo.append([site,name,'lookout'])
    require(len(todo)==48 and all(k in cfg['jobs'] for k in todo),'scope')
    return dict(cfg,phase_plan=sha(PLAN),phase_source=sha(Path(__file__)),jobs=todo,rejected=[],layout='phase'),model


def launch(dest,n):
    cfg,model=design()
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',study.job):
        runs.launch(dest,n)


def check(dest,out):
    cfg,model=design()
    with patch.object(study,'design',lambda:(cfg,model)):
        pipeline.collect(dest,out,12)


if __name__=='__main__':
    if sys.argv[1]=='run':launch(Path(sys.argv[2]),20)
    elif sys.argv[1]=='check':check(Path(sys.argv[2]),Path(sys.argv[3]))
    else:raise ValueError('offline modes only')
