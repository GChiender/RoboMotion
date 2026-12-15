"""Cross-check raw telemetry against both pre-existing C camera/IMU databases, WAL included."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import csv,json,shutil,sqlite3,sys,tempfile
from s2r_rgb.inputs import jsonl,write
from .long_source import SIZE,SOURCE,digest,longest,require

def compare(work,dest):
    base=SOURCE/'同步影像/时间对齐'
    origin=base/'逐帧IMU.sqlite3'
    sources=[origin,origin.with_name(origin.name+'-wal')]
    before={s.name:digest(s) for s in sources}
    pairs=jsonl(work/'replay/pairs.jsonl')
    frames=jsonl(work/'clock/frames.jsonl')
    first=pairs[0][0]['sequence'];last=pairs[-1][0]['sequence']
    epoch=pairs[0][0]['epoch']
    require(len(pairs)==SIZE and len(frames)==2*SIZE and last-first+1==SIZE,'coverage')
    with tempfile.TemporaryDirectory(dir=work) as temp:
        for s in sources:
            target=Path(temp)/s.name
            shutil.copyfile(s,target)
            require(digest(target)==before[s.name],'database snapshot')
        with closing(sqlite3.connect('file:'+str(Path(temp)/origin.name)+'?mode=ro',uri=True)) as db:
            rows=db.execute("""select camera,sequence,board_unix_ns,mjpg_file,offset_bytes,length_bytes,
                match_status,board_match_status,review_reason,previous_imu_ns,next_imu_ns
                from frame_imu_board where camera_epoch=? and sequence between ? and ? order by sequence,camera""",
                (epoch,first,last)).fetchall()
    require(before=={s.name:digest(s) for s in sources},'unstable source')
    categories=['strict_imu','board_imu','causal_three','both_strict']
    valid={k:[] for k in categories}
    events=Counter()
    report=[]
    require(len(rows)==2*SIZE,'database coverage')
    for i,pair in enumerate(pairs):
        seq=first+i
        ok=board=causal=True
        fields={'sequence':seq}
        for j,r in enumerate(pair):
            row=rows[2*i+j]
            dataset=frames[2*i+j]
            cam=r['camera']
            require(row[:6]==(cam,seq,r['board_ns'],cam+('/%07d.mjpg'%r['segment']),r['offset_bytes'],r['length_bytes'])
                and (dataset['camera'],dataset['source_seq'],dataset['sha256'])==(cam,seq,r['sha256']),'source identity')
            events[(cam,row[6],row[7],row[8])]+=1
            left=dataset['refs']['imu']
            ok &= row[6]=='matched'
            board &= row[7] in ('matched','matched_host_jitter')
            causal &= dataset['strict']
            if row[6]=='matched':
                require(row[9]<=r['board_ns']<=row[10] and row[10]-row[9]<=10000000,'bracket')
            if left['status']=='ok':
                require(left['stamp_ns']<=r['board_ns'] and left['host_ns']<=r['host_rx_mono_ns'],'causal')
            for k,v in zip(('strict_imu','board_imu','review','causal_three','imu_age_ns','bracket_ns'),
                     [row[6],row[7],row[8],int(dataset['strict']),left.get('age_ns'),row[10]-row[9] if row[9] and row[10] else None]):
                fields[cam+'_'+k]=v
        for k,v in zip(categories,[ok,board,causal,ok and causal]):
            if v:valid[k].append((epoch,seq))
        report.append(fields)
    info=dict(sources=before,frames=digest(work/'clock/frames.jsonl'),pairs=digest(work/'replay/pairs.jsonl'),
        records=len(rows),coverage={k:dict(count=len(ids),longest=longest(ids)) for k,ids in valid.items()},
        status=[dict(camera=a,strict=b,board=c,review=d,n=v) for (a,b,c,d),v in events.items()])
    dest.mkdir()
    with (dest/'associations.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=report[0])
        writer.writeheader();writer.writerows(report)
    write(dest/'joins.json',info)
    print(info['coverage'],info['status'])

if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
