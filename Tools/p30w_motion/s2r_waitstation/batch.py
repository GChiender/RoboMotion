"""One exclusive directory per scheduled job. An unfinished attempt is never overwritten."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,subprocess
from .scene import roster,plan,integrity,require,load,sha,G
PILOT=[('ok','K603'),('ok','K615'),('ok','K610'),('trip','K603'),('cut','K615'),('missing','K603'),('retag','K603')]

def batch(root,n,section='all'):
    require(1<=n<=16 and section in ('all','pilot','rest'),'arguments')
    jobs=PILOT+[p for p in roster() if p not in PILOT]
    if section=='pilot':jobs=PILOT
    if section=='rest':jobs=jobs[len(PILOT):]
    folder=root.parent/'运行日志'
    folder.mkdir(exist_ok=True)
    def one(pair):
        k,s=pair
        dest=root/k/s
        if dest.exists():
            require((dest/'核验/单穿.json').is_file() and load(dest/G/'设计.json')==plan(k,s)[0],'verify unfinished '+str(dest))
            print('kept',k,s,flush=True)
            return True
        with (folder/(k+'-'+s+'.log')).open('x') as out:
            result=subprocess.run([sys.executable,'-Bu','-m','s2r_waitstation.scene',str(root),k,s],
                                  stdout=out,stderr=subprocess.STDOUT)
        print(k,s,result.returncode,flush=True)
        return result.returncode==0
    with ThreadPoolExecutor(n) as pool:require(all(list(pool.map(one,jobs))),'incomplete')
if __name__=='__main__':batch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
