"""Follow-up only. Bracket the ideal static Coulomb threshold. No parameter changes."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import stand as s,stand_check as audit

MATERIAL={k+v:float(v)/1000 for k in 'XY' for v in ('035','040','050')}


def decode(code):
    s.require(code in MATERIAL,'unexpected case')
    return ('DW' if code[0]=='X' else 'SIDE'),MATERIAL[code]


def jobs():return [(tag,model,'zero') for tag in MATERIAL for model in ('sr9','fit1')]


def worker(args):
    setup=s.prepare
    def pose(stack,tag,model):
        return setup(stack,decode(tag)[0],model)
    with patch.dict(s.FRICTION,MATERIAL),patch.object(s,'prepare',pose):
        return s.worker(args)


def main(old,root):
    s.g.d.offline()
    out=root/'临界补测'
    out.mkdir()
    plan=s.PLAN.with_name('margin.md')
    files=[Path(__file__),Path(s.__file__),Path(audit.__file__),plan]
    s.g.sim.write(out/'预设.json',dict(jobs=jobs(),friction=MATERIAL,source={str(f.relative_to(s.g.ROOT)):s.sha(f)
                       for f in files},main=s.sha(root/'试次.csv')))
    with s.g.ProcessPoolExecutor(4) as pool:res=list(pool.map(worker,[(out,old,*j) for j in jobs()]))
    s.csv_out(out/'试次.csv',res)
    wheels=[];detail=[]
    with patch.dict(s.FRICTION,MATERIAL):
        for row in audit.read(out/'试次.csv'):
            tag=row['surface'];model=row['model']
            prior=root/(decode(tag)[0]+'_'+model+'_zero.npz')
            with np.load(prior) as z:initial=np.r_[z['initial'],z['raw']]
            w,a=audit.check(row,old,out,{}, {(tag,model):initial})
            detail.append(a);wheels.extend(w)
    s.require(len(wheels)==48 and len(detail)==12,'checks')
    s.csv_out(out/'四轮.csv',wheels)
    s.csv_out(out/'朝向及初态.csv',detail)
    print('checked',len(detail),len(wheels))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
