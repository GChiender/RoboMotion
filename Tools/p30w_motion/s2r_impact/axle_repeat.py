from pathlib import Path
import sys
from .axle_roll import q,batch
from .axle_rank import verify

def run(o,main,cc,out):
    for tag,keys in [('dev',q.TRAIN),('review',q.REVIEW)]:
        batch(o,main,cc,out/tag,keys,verify(out),True)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
