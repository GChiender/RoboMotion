"""First sampled crossing brackets within a single manual rotation."""
import csv
import io
from inventory import HERE, read, collect, unwrap, need, HALF, MS, load_vendor, np

def table():
    load_vendor()
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow('label target_deg status command_board_ns before_board_ns first_ge_board_ns before_ms first_ge_ms bracket_ms before_angle_deg first_ge_angle_deg before_error_deg first_ge_error_deg'.split())
    for name,sign in [('原地左旋_001',1),('原地右旋_001',-1)]:
        c=read(HERE/'result.json')['labeled'][name]['clip']
        h,t,yaw,g,ah,a,x,y,z=collect(*c['host_bounds'],[])
        start=int(a[np.flatnonzero(z!=0)[0]])
        need(start==c['command_board_ns'][0],"mismatched command")
        v=unwrap(t,h,yaw)
        v-=np.median(v[(t>=start-HALF)&(t<start)])
        need(abs(float(np.median(v[t>=t[-1]-HALF]))-c['local_degrees'])<1e-7,"endpoint differs")
        for goal in [10,15,30,60,90,180,360]:
            hits=np.flatnonzero((t>=start)&(sign*v>=goal))
            if not len(hits):
                w.writerow([name,sign*goal,'not_reached',start]+[""]*9)
                continue
            i=hits[0]
            need(i>0 and sign*v[i-1]<goal,"no bracket")
            w.writerow([name,sign*goal,'passing_only',start,t[i-1],t[i],(t[i-1]-start)/MS,
                      (t[i]-start)/MS,(t[i]-t[i-1])/MS,v[i-1],v[i],v[i-1]-sign*goal,v[i]-sign*goal])
    return buf.getvalue()

if __name__=="__main__":
    s=table()
    path=HERE/'crossings.csv'
    if path.exists():
        need(s==path.read_text(),"table differs")
    else:
        with path.open('x') as f:
            f.write(s)
    print(s)
