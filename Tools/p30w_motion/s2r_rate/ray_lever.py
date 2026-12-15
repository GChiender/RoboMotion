from .ray_run import SOURCES, SIM, HERE, Reader, read, write, require, digest, ray, project, cv2, np, Path, sys
from .ray_offset import move
HW=SIM/'视觉/双摄场景01/intrinsic/正式/机身.csv'
PIN='f70beed401815939ada2dd687ca51f916dcbdde6b6dab35130348f8508d99728'
def evaluate(dest):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(21)
    for src,h in {**SOURCES,HW:PIN}.items():require(digest(src)==h,src.name)
    pairs=read(HERE/'正式/帧对.csv')
    out=[];table=[]
    modes=dict(infinite=1e30,m2=2,m4=4,m8=8,m16=16,reverse=-4)
    for cam in ('video0','video2'):
        cfg,=[r for r in read(HW) if r['inferred_cam']==cam]
        c=np.array([float(cfg['box_x']),0.,float(cfg['box_z'])])
        reader=Reader(cam)
        for row in pairs:
            if row['camera']!=cam:continue
            i,j=int(row['seq']),int(row['next_seq'])
            x,y=reader.correspondences(i,j)
            require(len(x)==int(row['matches']),'matching')
            if row['supported']!='1':continue
            Q=reader.pose(reader.board[i]).T@reader.pose(reader.board[j])
            start=ray(x,reader.f,reader.k)
            line=dict(camera=cam,seq=i,group=row['group'],window=row['window'],matched=len(x))
            for label,d in modes.items():
                xy=project(move(c,Q,reader.m,start,d),reader.f,reader.k)
                v=np.linalg.norm(xy-y,axis=1)
                require(np.isfinite(v).all(),'projection')
                line[label]=round(float(np.median(v)),5)
            require(line['infinite']==float(row['full_med']),'base mismatch')
            table.append(line)
        print(cam,len(table),flush=True)
    for g in ('D1','D2'):
        for c in ('video0','video2','both'):
            rows=[r for r in table if r['group']==g and c in ('both',r['camera'])]
            for m,d in modes.items():
                v=np.array([r[m] for r in rows])
                out.append(dict(group=g,camera=c,mode=m,n=len(v),median=round(float(np.median(v)),5),
                   p95=round(float(np.percentile(v,95)),5),worse=sum(r[m]>r['infinite'] for r in rows)))
    write(dest/'偏心.csv',table)
    write(dest/'距离.csv',out)
if __name__=='__main__':
    import tempfile
    if sys.argv[1]=='verify':
        with tempfile.TemporaryDirectory() as tmp:
            evaluate(Path(tmp))
            for p in Path(tmp).iterdir():require(digest(p)==digest(HERE/'正式'/p.name),p.name)
            print('MATCH 2 additional lever tables')
    else:
        evaluate(Path(sys.argv[1]))
