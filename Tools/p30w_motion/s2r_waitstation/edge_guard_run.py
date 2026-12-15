"""Shadow evaluation. Raw sensor values are never used as scene labels."""
from .edge_sweep import *
from .edge_guard import guard
from .edge_mask import place
from .edge import cover

def paired(row):
    s=row['site']
    q,doc,rgb,clock=load(row)
    spec=json.loads((SRC/row['arm']/s/'单穿/设计.json').read_bytes())
    b,name,k=spec['jobs'][0][:3]
    c=spec['cases'][b]['cfg']['conditions'][k][s]
    room=scene.Room(bank()['maps'][s],1.5)
    hist=np.zeros((2,2,3,3),dtype=int)
    alerts=[]
    digest=sha256()
    for i,(t,cam,raw,code) in enumerate(clock.tolist()):
        target=foreground(c,None,t-4*cam,doc['start'])
        prior=rgb[i]
        alt=room.frame(sample(q,t,cam),cam,target)
        digest.update(alt.tobytes())
        for j,(x,rv,cv) in enumerate(((prior,raw,code),(alt,*vote(alt)))):
            v=guard(Image.fromarray(x),rv)
            require(cv==v or (cv==0 and v==2),'revoked veto')
            hist[j,cam,cv,v]+=1
            if v!=cv:alerts.append((s,t,cam,j,v))
    records=[]
    for j,light in enumerate((1.25,1.5)):
        for cam in (0,1):
            x=hist[j,cam]
            records.append(dict(site=s,cam=cam,light=light,frames=int(x.sum()),unchanged_clear=x[0,0],
                   alarm=x[1,1],unknown=x[2,2],additional=x[0,2],digest=(row['rgb'] if j==0 else digest.hexdigest())))
    print('guard',s,len(alerts),alerts[:1],flush=True)
    return records

def main(out,n):
    require(1<=n<=3,'cpu')
    scene.compile_rays()
    with ProcessPoolExecutor(n) as pool:results=list(pool.map(paired,roster()))
    out.mkdir()
    table(out/'追加否决.csv',[r for group in results for r in group])

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
