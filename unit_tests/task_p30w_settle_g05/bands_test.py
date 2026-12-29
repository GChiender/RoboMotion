from relief import Unwind,trial,run,ROOT
import sys
def experiment(k):
    group,key=k
    return dict(group=group,**trial(key,Unwind))
if __name__=='__main__':
    Unwind.family=sys.argv[3]
    run(ROOT/sys.argv[1],sys.argv[4:],int(sys.argv[2]),experiment)
