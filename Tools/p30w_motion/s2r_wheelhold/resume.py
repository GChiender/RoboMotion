"""Resume only a stopped local batch. Preserve partial runs outside the sealed result."""
import os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .patrol import jobs,design,batch,run,require,HERE
from .roll import real

def assess(pair):
    arm,site=pair;d=HERE/'回场'/arm/site
    spec=design(arm,site)[0]
    run.assess(d/run.G,d/'核验',1,spec)
    return pair

def recover(stash):
    require(stash.is_relative_to(HERE) and stash.resolve()==stash,'stash')
    stash.mkdir()
    root=HERE/'回场'
    pending=[];inventory=[]
    for arm,site in jobs():
        d=root/arm/site
        if not d.exists():continue
        require(d.resolve()==d,'alias')
        base=d/'单穿'
        orig=HERE/f'{arm}-{site}.log'
        part=stash/arm/site
        if (d/'核验/单穿.json').is_file():result='kept'
        elif (base/'回执.json').is_file():
            result='score'
            pending.append((arm,site))
            if (d/'核验').exists():
                part.mkdir(parents=True)
                os.rename(d/'核验',part/'核验')
        else:
            part.parent.mkdir(parents=True,exist_ok=True)
            os.rename(d,part)
            if orig.is_file():os.rename(orig,part/orig.name)
            result='redo'
        inventory.append(dict(arm=arm,site=site,recovery=result))
    real.table(stash/'沿用.csv',inventory)
    with ProcessPoolExecutor(5) as pool:list(pool.map(assess,pending))
    batch(root,18)
if __name__=='__main__':recover(HERE/sys.argv[1])
