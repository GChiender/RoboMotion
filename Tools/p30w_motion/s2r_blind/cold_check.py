"""Independent counts for reconstructed outputs. All references must resolve to the verified mirror."""
import os,sys,csv,stat,json
from pathlib import Path
from collections import Counter
from .cold_restore import check,emit,anchors,path_key

def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def census(mirror,tree):
    pins=anchors(mirror/'anchors.json')
    data=rows(tree/'批次.csv')
    check(len(data)==len(pins)==32 and {r['batch'] for r in data}==set(pins),'missing batch')
    verify={}
    for folder,_,names in os.walk(mirror/'objects'):
        for name in names:
            st=(Path(folder)/name).lstat()
            check(stat.S_ISREG(st.st_mode) and not (st.st_mode&0o222),'unexpected original')
            verify[(st.st_dev,st.st_ino)]=st.st_size
    check(len(verify)==48521 and sum(verify.values())==43621258199,'mirror not de-duplicated as expected')
    stats=[]
    for row in data:
        batch=path_key(row['batch'])
        read=Counter()
        logical={r['file'] for r in rows(tree/'巡检库.csv')} if row['kind']=='patrol' else set()
        for folder,_,names in os.walk(tree/batch):
            for name in names:
                p=Path(folder)/name
                st=p.lstat()
                check(stat.S_ISREG(st.st_mode),'nonregular path')
                if (st.st_dev,st.st_ino) in verify:
                    read['linked']+=1
                else:
                    logical.remove(p.relative_to(tree/batch).as_posix())
                    read['sqlite']+=1
                read['bytes']+=st.st_size
        check(not logical and read['linked']==int(row['exact_bytes']) and read['sqlite']==int(row['logical_sqlite'])
              and read['linked']+read['sqlite']==int(row['restored_files'])
              and pins[batch][:2]==[int(row['payload']),int(row['payload_bytes'])],'count mismatch')
        stats.append(dict(batch=batch,typed=row['kind'],linked=read['linked'],database=read['sqlite'],logical_bytes=read['bytes']))
    emit(tree/'目录核对.csv',stats)
    print('census',len(stats),sum(r['linked'] for r in stats),sum(r['database'] for r in stats),sum(r['logical_bytes'] for r in stats))

def evidence(folder,expected):
    pins=anchors(folder/'anchors.json')
    review=json.loads((folder/'回读.json').read_text())
    check(review['batches']==len(pins)==32 and review['sim_versions']==29,'batch counts')
    results=rows(folder/'目录核对.csv')
    check(len(results)==len(pins) and {r['batch'] for r in results}==pins.keys(),'batch labels')
    check(sum(int(r['linked']) for r in results)==review['exact_byte_paths']==588970,'raw file counts')
    check(sum(int(r['database']) for r in results)==review['logical_sqlite']==31,'database counts')
    check(len(rows(folder/'巡检库.csv'))==31 and all(r['logical_equal']=='1' for r in rows(folder/'巡检库.csv')),'sqlite count')
    frames=rows(folder/'逐帧.csv')
    check(len(frames)==18 and all(sum(int(r['frames']) for r in frames if r['camera']==cam)==5301
                                  for cam in ('video0','video2')),'camera count')
    check(sum(int(r['directed'])+int(r['parent']) for r in frames)==10602,'index count')
    check({r['table_name']:int(r['rows']) for r in rows(folder/'数据表.csv') if r['plain_equal']=='1'}
          =={'runs':1,'imu':107231,'joints':268062,'events':10602},'pg count')
    for name in ['目录核对.csv','批次.csv','巡检库.csv','回读.json','逐帧.csv','数据表.csv','遥测.csv','anchors.json']:
        check((folder/name).read_bytes()==(expected/name).read_bytes(),'difference '+name)
    print('MATCH cold evidence')

if __name__=='__main__':
    mode,a,b=sys.argv[1:]
    check(mode in ('census','evidence'),'invalid mode')
    (census if mode=='census' else evidence)(Path(a),Path(b))
