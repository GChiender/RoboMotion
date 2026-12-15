"""Exploratory checks after the original held-out measurements. All locked measurements remain intact."""
from s2r_drift.parallax_score import *
def allcontrols(out):
    results=[];angles=[]
    for h in ['h50','h75','h90']:
        def convert(rows):return [dict(r,h50=r[h])for r in rows]
        lim=calibrate(convert(decorate(out,'D1')))
        for g in ('D1','D2'):
            x=convert(read(out/(g+'窗口.csv')))
            probes=vote(convert(read(out/(g+'像素探针.csv'))),lim,('mask','px','seq'))
            windows=vote(x,lim,('variant','event','turns','seq'))
            tag=dict(measure=h,group=g,cap0=lim['video0']['aux'],cap2=lim['video2']['aux'])
            for k in ('plane','moving','layers','radial'):
                for size in SIZES:results.append(dict(**tag,case=k,px=size,**count([u for u in probes if u['mask']==k and float(u['px'])==size])))
            for k in ('quiet','local','loop','nearest','one_step'):
                results.append(dict(**tag,case=k,px='',**count([u for u in windows if u['variant']==k and int(u['turns'])<2])))
    for g in ('D1','D2'):
        for r in read(out/(g+'窗口.csv')):
            if r['variant']!='loop' or r['turns']!='1':continue
            z=float(r['yaw_deg'])
            angles.append(dict(group=g,event=r['event'],camera=r['camera'],seq=r['seq'],h50=r['h50'],
                yaw_integral=z,after_turn=z-360*np.sign(z),imu_gap=int(int(r['board_gap_ns'])>1e7 or int(r['host_gap_ns'])>2e7)))
    write(out/'事后分位检验.csv',results);write(out/'整圈角差.csv',angles)
    print('yaw',[(g,metrics([abs(x['after_turn']) for x in angles if x['group']==g]),sum(x['imu_gap'] for x in angles if x['group']==g))for g in ['D1','D2']])

def crouch(s,out):
    trial=Trial(s,out,'D2')
    meta=out.parent.parent/'原厂策略闭环/时钟与执行响应01/跨场原片/sessions.json'
    c=json.loads(meta.read_text())['cases']['D27']
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    active=[i for i in range(5150,5301) if all(c['start_ns']<=trial.when(cam,i)<c['end_ns'] for cam in CAMS)]
    z=lines(signed(out.parent/'本台图像时序01','full.jsonl'))
    limits=json.loads((out/'冻结.json').read_text())['limit']
    rows=[];pairs=[];groups=[]
    for tag,isim in [('before',range(min(active)-12,min(active)-1)),('sit',active[:-1]),('after',range(max(active)+7,max(active)+18))]:
        group=[]
        for i in isim:
            t=[trial.evaluate((cam,i,i+1,0,0))[0][0]for cam in CAMS]
            for a in t:
                a.update(stage=tag,variant='adjacent',alarm=int(z[i]['alarm']),imu_gap=int(a['host_gap_ns']>20e6 or a['board_gap_ns']>10e6))
            rows.extend(t)
            y=[a['dy'] for a in t]
            ok=all(x is not None for x in y)
            row=dict(stage=tag,seq=i,dy0=y[0],dy2=y[1],alarm=int(z[i]['alarm']),same=int(y[0]*y[1]>0) if ok else None,
              common=np.mean(y) if ok else None,wpeak=max(a['peak_rad_s']for a in t),
              original=decide([r['h50']for r in t],[limits[c]['all']for c in CAMS]),
              aux=decide([r['h50']for r in t],[limits[c]['aux']for c in CAMS]))
            group.append(row);pairs.append(row)
        groups.append(dict(stage=tag,n=len(group),usable=sum(q['aux']!=-1 for q in group),high=sum(q['aux']==1 for q in group),
            h50med0=metrics([a['h50']for a in rows if a['camera']=='video0' and a['stage']==tag])['p50'],
            h50med2=metrics([a['h50']for a in rows if a['camera']=='video2' and a['stage']==tag])['p50'],
            vertical_abs_med=metrics([abs(q['common']) if q['common'] is not None else None for q in group])['p50'],
            marked=sum(q['alarm'] for q in group),same=sum(q['same']==1 for q in group),
            vertical_over1_same=sum(q['same']==1 and min(abs(q['dy0']),abs(q['dy2']))>1. for q in group),
            vertical_under_minus1=sum(q['same']==1 and max(q['dy0'],q['dy2'])< -1. for q in group)))
    write(out/'坐下背景.csv',rows);write(out/'坐下逐对.csv',pairs);write(out/'坐下汇总.csv',groups)
    dump(out/'事后来源.json',dict(stamps=[c['start_ns'],c['end_ns']],metadata=digest(meta),code=digest(Path(__file__)),
        images={cam:{str(i):trial.meta[cam,i]['sha256'] for i in sorted({a['seq']+k for a in rows for k in (0,1)})} for cam in CAMS}))
    print(groups)
if __name__=='__main__':
    s,out=map(Path,sys.argv[1:])
    allcontrols(out);crouch(s,out)
