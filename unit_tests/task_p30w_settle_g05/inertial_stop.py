"""Look at the instant the internal slew reaches zero but roll and pitch are still evolving."""
from contact_response import *
def entries(label):
    if label=='stopped':
        return [k for k in affected()if k[4]>=13]+[('step',.9,-1.3,i,j,1,150)for i,j in product((150,173,181,187),(13,14,16))]
    return tasks(label)

class Motion(Support):
    start='contact'
    actions=('r',)
    memory_test='forward+lateral'
    support_test='roll'
    def reset(self):
        super().reset()
        self.returning=False
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if self.gap and z<-MID and self.previous_request<-MID and mode=='walk':
            self.returning=True
            self.at_rest=abs(self.velocity[2])<1e-8
            self.retained=abs(self.velocity[2])>=LIVE-1e-8
            self.chassis=omega[0]*gravity[1]<0.
            self.tipping=omega[1]*gravity[0]>0 and gravity[0]<0.
            self.memory_test='forward+lateral'
            self.start='contact'
            if self.at_rest:
                self.actions=()
                if self.tipping and np.linalg.norm(omega)>.06:
                    self.actions=tuple(self.support_test.split('+')) if self.support_test!='off'else ()
            elif not self.retained:
                if self.chassis:
                    self.actions=('r',)
                    self.start='fresh+neutral'
                else:self.actions=()
            else:self.actions=('r',)
        if mode!='walk' or z>=-MID:
            self.returning=False
            self.actions=()
        return super().step(omega,gravity,q,dq,command,mode)

def one(job):
    label,k=job
    c=Motion();c.support_test=label
    item=dict(label=label,mu=k[1],r=k[2],n=k[3],pause=k[4],m=k[-1])
    try:
        v=straight(k,lambda:c)
        item.update(status='ok'if v['quiet500'] and not any(v[x]for x in ('ref_change','pre','wheel','clips'))else 'limits',**v)
    except (ValueError,KeyError,AssertionError)as e:item['status']=repr(e)
    item.update(trims=c.trims,tilt=c.tilt_peak)
    return item

if __name__=='__main__':
    names=sys.argv[4:]
    with ProcessPoolExecutor(int(sys.argv[2]))as pool:out=list(pool.map(one,product(names,entries(sys.argv[3]))))
    tl.table(ROOT/sys.argv[1],sorted(out,key=lambda r:-len(r)))
    for name in names:
        a=[r for r in out if r['label']==name]
        b=[r for r in a if r['status']=='ok']
        print(name,len(b),'/',len(a),[(r['n'],r['pause']) for r in a if r['status']!='ok'],*[round(max(abs(r[k])for r in b),4) for k in ('tilt','trims','error','peak_xy')]if b else [])
