"""Rebuild route and camera indices from archived checksums and clock records."""
import sqlite3,sys,json
from pathlib import Path
from contextlib import closing
from s2r_frontier.bundle import safe_copy,table,sha,check,require
from .store import ROOT,BASE
from s2r_clock.catalog import put

PREVIOUS='ad85929170a8da6dc456998c0d3ee728fadd68f3a377f3b239e25d7316e6e970'
MANIFEST='41dcdc2c485418f955f950bff547f2b718ca86413b7678e225a5ef32d20d4a52'
KEYS={'对比/完整记录':'routes','对比/分组':'groups','long/summary/对照':'tapes','stress/watch/复核':'watch',
      'stress/时钟对照':'extra_hold','long/links/associations':'links','long/native/预算':'budget',
      '双地面/布局':'new_layout','contact/正式/姿态扰动':'mount','contact/正式/时钟':'shifts',
      '训练/逐图预测':'calibration','stress/check/撤力核验':'pulse_end','drift/check/物理代价':'traction'}
for prefix,label in [('提前核验','predict'),('停车核验','hold'),('限时核验','pulse'),('双核验','fresh'),('补核验','extra')]:
    for cn,en in [('任务','routes'),('回执','acks'),('取证','photos'),('到位','arrival'),('选择','actions')]:
        KEYS[prefix+'/'+cn]=label+'_'+en

def rows(f):
    with f.open() as stream:
        for line in stream:yield json.loads(line)

def frame_rows(root):
    sources=iter(rows(root/'clock/frames.jsonl'))
    seen=set()
    for i,(r,pair,gpu) in enumerate(zip(rows(root/'delivery/full.jsonl'),rows(root/'replay/pairs.jsonl'),
                                     rows(root/'replay/gpu.jsonl'),strict=True)):
        frames={a['camera']:a for a in [next(sources),next(sources)]}
        for video,decision in zip(pair,gpu['views'],strict=True):
            camera=video['camera']
            f=frames[camera]
            require(camera==decision['camera'] and f['sha256']==decision['sha256']==video['sha256'] and
                f['source_seq']==r['source_seq']==video['sequence']==gpu['seq']==11099+i and
                f['host_ns']==video['host_rx_mono_ns'] and r['ready_ns']==gpu['done'],'join')
            require(f['sha256'] not in seen,'duplicate')
            seen.add(f['sha256'])
            item=dict(sequence=r['source_seq'],camera=camera,segment=f['segment'],frame_index=f['idx'],
                offset_bytes=video['offset_bytes'],length_bytes=video['length_bytes'],sha256=f['sha256'],
                stamp_ns=f['stamp_ns'],board_ns=f['board_ns'],uncertainty_ns=f['uncertainty_ns'],host_ns=f['host_ns'],
                dequeue_ns=f['dequeue_ns'],pair_received_ns=r['received_ns'],ready_ns=r['ready_ns'],
                pair_age_ns=r['age_ns'],synchronized=int(f['strict']),pair_three=int(r['strict_links']),
                alarm=int(decision['full']['alarm']),people=decision['full']['people'],kind=decision['full']['kind'],
                ego_valid=int(decision['ego_valid']),people_risk=int(r['people_risk']))
            for source in ('imu','state','target'):
                ref=f['refs'][source]
                for name in ('status','age_ns','chunk','line','stamp_ns','host_ns'):item[source+'_'+name]=ref.get(name)
            yield item
    require(next(sources,None) is None and len(seen)==12800,'coverage')

def index(o,previous,out):
    root=o/ROOT
    require(sha(previous)==PREVIOUS and sha(root/'SHA256SUMS')==MANIFEST,'wrong input')
    files=check(root)
    files[root/'SHA256SUMS']=MANIFEST
    files[o/BASE/'SHA256SUMS']=sha(o/BASE/'SHA256SUMS')
    require(len(files)==5936,'missing file')
    safe_copy(previous,out)
    with closing(sqlite3.connect(out)) as db,db:
        n=0
        for f,digest in sorted(files.items()):
            name=f.relative_to(o).as_posix()
            db.execute('insert into files(path,groupset,bytes,sha256) values(?,?,?,?)',(name,'arrival',f.stat().st_size,digest))
            if f.suffix!='.csv':continue
            field=f.relative_to(root).with_suffix('').as_posix()
            tbl='k_'+KEYS.get(field,'source_%03d'%n)
            count,names=table(db,f,tbl)
            db.execute('insert into sources(path,table_name,rows,sha256) values(?,?,?,?)',(name,tbl,count,digest))
            db.executemany('insert into fields(table_name,field,origin) values(?,?,?)',[(tbl,k,v) for k,v in names.items()])
            n+=1
        put(db,'k_frames',list(frame_rows(root/'long')))
        db.execute('create unique index paired_clock on k_frames(sequence,camera)')
        db.execute('create unique index run_context on k_routes(site,model,surface,timing,variant)')
        db.execute('create view arrival_runs as select r.*,f.bytes from k_routes r join files f on r.source=f.path and f.sha256=r.trace')
        db.execute("create view arrival_review as select * from arrival_runs where strict=0 or lost=1")
        db.execute("create view timing_camera as select f.*,f.host_ns-f.stamp_ns as to_host_ns,f.ready_ns-f.pair_received_ns as processing_ns from k_frames f")
        db.execute("""create view action_vs_extended_stop as select r.site,r.variant,r.strict,r.reason,t.after_natural_ms
            from arrival_runs r join k_extra_hold t on r.site=t.site and r.trace=t.trace
            where (r.variant='hold' and t.trial='continuous') or (r.variant='pulse' and t.trial='pulse')""")
        for q,expected in [('select count(*) from arrival_runs',849),('select count(distinct site) from arrival_runs',168),
          ('select count(distinct trace) from arrival_runs',443),('select count(*) from action_vs_extended_stop',6),
          ("select count(*) from timing_camera where pair_three=1",12764),('select count(*) from k_links',6400),
          ("select sum(strict) from arrival_runs where model='sr9' and timing='D' and surface='DW' and variant='pulse' and site not like 'K%'",155)]:
            require(db.execute(q).fetchone()==(expected,),q)
        require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'db')
        counts=dict(files=db.execute('select count(*) from files').fetchone()[0],csv_rows=db.execute('select sum(rows) from sources').fetchone()[0],
            tables=db.execute("select count(*) from sqlite_schema where type='table'").fetchone()[0],
            views=db.execute("select count(*) from sqlite_schema where type='view'").fetchone()[0],new_sources=n,derived_frames=12800)
    print(counts,sha(out))
    return counts
if __name__=='__main__':index(*map(Path,sys.argv[1:]))
