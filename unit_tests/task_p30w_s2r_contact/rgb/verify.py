"""Second implementation, integer-time, raw IMU/state/MIT packet recovery and independent decision loops."""
import bisect,csv,gzip,hashlib,json,sys,struct
from collections import defaultdict
from pathlib import Path

MS=10**6
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stream(p):
    return list(map(json.loads,p.open()))
def table(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def meta(p):
    return json.loads(p.read_bytes())

def cameras(root,folder):
    raw=folder.parent/'交付复核01'
    m=meta(raw/'current_source.json')
    streams=defaultdict(list)
    topics={'latentos/imu':'imu','latentos/joint_state':'state','latentos/joint_command_mit':'target'}
    images={}
    for key,expected in sorted(m['sources'].items()):
        p=root/key
        assert sha(p)==expected
        if p.suffix=='.gz':
            with gzip.open(p) as f:
                for i,line in enumerate(f,1):
                    topic=line.split(b',',3)[2].decode().strip('"')
                    if topic not in topics:continue
                    _,host,name,hexwire=json.loads(line)
                    packet=bytes.fromhex(hexwire)
                    assert packet[:4]==b'LOCD' and name==topic
                    stamp=struct.unpack_from('<q',packet,17)[0]
                    streams[topics[name]].append((stamp,host,int(p.name.split('.')[0]),i))
        else:images[(p.parent.name,int(p.stem))]=(p.with_suffix('.mjpg'),stream(p))
    print('packets',{k:len(v) for k,v in streams.items()})
    rows=stream(raw/'current_clocks.jsonl')
    assert len(rows)==1152 and sha(raw/'current_clocks.jsonl')==m['sha256']
    positions={k:list(zip(*v)) for k,v in streams.items()}
    bad=[]
    for i,r in enumerate(rows):
        assert r['batch']==i//2 and r['camera']==('video0','video2')[i%2]
        file,data=images[(r['camera'],r['segment'])]
        cam=data[r['idx']]
        with file.open('rb') as fp:
            fp.seek(cam['offset_bytes'])
            assert hashlib.sha256(fp.read(cam['length_bytes'])).hexdigest()==r['sha256']
        assert cam['sequence']==4473+i//2==r['sequence']
        t,h=cam['board_unix_ns'],cam['host_rx_mono_ns']
        assert t==r['board_ns'] and h==r['host_ns']
        assert cam['board_dequeue_mono_ns']-cam['v4l2_mono_ns']==r['dequeue_ns']
        for k,(stamps,hosts,chunks,lines) in positions.items():
            j=bisect.bisect_right(stamps,t)-1
            while j>=0 and hosts[j]>h:j-=1
            assert j>=1 and 0<=t-stamps[j]<=(10 if k=='imu' else 4)*MS
            q=r['refs'][k]
            assert streams[k][j]==tuple(q[v] for v in ('stamp_ns','host_ns','chunk','line'))
            if hosts[j]-hosts[j-1]>20*MS or stamps[j]-stamps[j-1]>(10 if k=='imu' else 4)*MS:
                bad.append((i//2,k,hosts[j]-hosts[j-1]))
            if k=='imu':
                lo=bisect.bisect_left(stamps,t-2000*MS)
                est=min(h-r['dequeue_ns'],t+min(hosts[jj]-stamps[jj] for jj in range(lo,j+1)))
                assert est==r['raw_estimate_ns']
    assert bad==[(8,'imu',27102386)]
    print('all cameras, timestamps, 3456 telemetry positions match, prior gaps',bad)
    return rows

def verify(root,folder):
    cams=cameras(root,folder)
    report=meta(folder/'report.json')
    checks=table(folder/'ticks.csv')
    parts=table(folder/'intervals.csv')
    reference=stream(folder/'original1.jsonl')
    tables=stream(folder/'validity.jsonl')
    for tag,r in report['results'].items():
        src=folder.parent/'实速回放01/async.jsonl' if tag=='prior' else folder/(tag+'.jsonl')
        assert sha(src)==r['sha256']
        results=stream(src)
        table1=[q for q in tables if q['tag']==tag]
        segments=[x for x in parts if x['tag']==tag]
        assert len(table1)==len(results)==576 and len(segments)==575
        for k,(row,z) in enumerate(zip(results,table1)):
            f=cams[2*k:2*k+2]
            offset=row['origin']-row['base']
            for j,x in enumerate(row['views']):
                assert x['exact'] and x['sha256']==f[j]['sha256']
                if tag!='prior':assert x==reference[k]['views'][j]
                assert row['due'][j]+offset==f[j]['host_ns']
                assert row['due'][j]<=row['arr'][j]<=row['begin'][j]<row['end'][j]<=row['infer']
            for name,stage in [('first','early'),('full','done')]:
                q=z[name];t=offset+row[stage]
                assert t==q['ready_ns'] and q['age_ns']==t-min(x['raw_estimate_ns'] for x in f)
                assert bool(q['invalid'])==(q['age_ns']+q['conversion_ns']>250*MS or q['gap_ns']>250*MS)
                if k:
                    prev=table1[k-1][name]
                    due=min(x['raw_estimate_ns'] for x in cams[2*k-2:2*k])+250*MS-prev['conversion_ns']
                    duration=t-prev['ready_ns']
                    stale=duration if prev['invalid'] else min(duration,max(0,t-due))
                    assert int(segments[k-1][name+'_stale_ns'])==stale
                    v='elapsed' if name=='full' else name
                    assert int(segments[k-1][v+'_beyond_expiry_ns'])==max(0,t-due)
        for phase in [x for x in checks if x['tag']==tag]:
            i=good=strict=prefix=length=0
            alive=True
            key=phase['stage']
            for t in range(int(phase['start'])+int(phase['phase'])*MS,int(phase['stop']),20*MS):
                ok=all_ok=True
                while i<len(table1) and table1[i][key]['ready_ns']<=t:
                    ok&=not table1[i][key]['invalid']
                    all_ok&=i!=8
                    i+=1
                assert i>0
                a=table1[i-1][key]
                ok&=not a['invalid'] and a['age_ns']+t-a['ready_ns']+a['conversion_ns']<=250*MS
                all_ok&=i-1!=8 and ok
                alive&=ok
                length+=1
                good+=ok
                strict+=all_ok
                prefix+=alive
            assert (length,good,strict,prefix)==tuple(int(phase[x]) for x in ('ticks','fresh_ticks','strict_points','prefix_ticks'))
        print(tag,'ticks and terms match')
    old=stream(folder/'old.jsonl')
    source=root/'P30W双RGB_20261211/v10/predictions.jsonl.gz'
    with gzip.open(source) as f:
        for z,y in zip(old,map(json.loads,f),strict=True):
            assert z['exact'] and z['first_exact'] and not z['lost']
            assert z['sha256']==y['sha256'] and z['alarm']==y['V10']['alarm']
            key=hashlib.sha256(json.dumps([y['ego'],y['V10']],sort_keys=True,separators=(',',':')).encode()).hexdigest()
            assert key==z['ref_sha256']==z['detail_sha256']
    print('old',len(old),'all detailed hashes match')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    verify(*map(Path,sys.argv[1:]))
