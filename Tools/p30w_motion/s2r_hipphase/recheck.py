"""Reproduce numeric histories from the frozen seeds or independently recompute audit tables."""
import tempfile,sys,json
from . import audit,transfer,score
from .source import *
from s2r_rebound.recheck import same
def rebuild(n):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest=Path(tmp)
        transfer.run(dest,n)
        for record in read(HERE/'复演/摘要.csv'):
            p=Path(record['record'])/(record['arm']+'.npz')
            require(sha(dest/p)==record['file']==sha(HERE/'复演'/p),'rebuild '+str(p))
        for name in ('摘要.csv','方案.json'):require(sha(dest/name)==sha(HERE/'复演'/name),name)
        print('九份输入、180 组预测与记录一致')
def check(n):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest=Path(tmp)
        score.run(HERE/'复演',dest/'分析',n)
        audit.run(HERE/'巡检',dest/'评估',n)
        audit.extension(HERE/'新场',dest/'新场评估',n)
        for folder in ['分析','评估','新场评估']:same(HERE/folder,dest/folder)
        print('全部动作和巡检评估重算一致')
if __name__=='__main__':
    n=int(sys.argv[2]);require(1<=n<=24,'workers')
    {'rebuild':rebuild,'check':check}[sys.argv[1]](n)
