"""Prefix recomputation. Future frames are not provided to either observer."""
import tempfile,sys,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from s2r_contactfit.vision_run import *
from s2r_contactfit import vision_score as scoring


def check(job):
    batch,light,last=job
    sub='轻量' if light else ''
    base=path/batch/sub
    scale=json.loads((base/'scale.json').read_text())
    first=EPOCHS[batch][0]
    obs,frames,lat=sequence(pairs[:last+1],meta[:2*last+2],first,last,scale,cheap if light else look)
    with tempfile.TemporaryDirectory() as tmp:
        z=Path(tmp)
        dest=z/batch/sub
        dest.mkdir(parents=True)
        table(dest/'轨迹.csv',obs)
        table(z/batch/'来源.csv',frames)
        for fp in (dest/'轨迹.csv',z/batch/'来源.csv'):
            old=path/fp.relative_to(z)
            data=old.read_bytes().splitlines(keepends=True)[:len(fp.read_bytes().splitlines())]
            require(fp.read_bytes()==b''.join(data),'prefix mismatch '+str(job))
        if last==EPOCHS[batch][1]:
            import shutil
            shutil.copyfile(base/'耗时.csv',dest/'耗时.csv')
            scoring.score(z,batch,sub)
            for key in ('评分','指标','惯导低速','时间'):require(f.digest(base/(key+'.csv'))==f.digest(dest/(key+'.csv')),key)
    return batch,sub,last,len(obs)


if __name__=='__main__':
    offline()
    path=Path(sys.argv[1])
    verify(path)
    pairs,meta=source()
    jobs=[(batch,light,last) for batch,lasts in [('D1',[4796]),('D2',[4926,5031,5048])]
           for light in [False,True] for last in lasts]
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(check,jobs))
    print('prefix',result,sum(k[-1] for k in result))
