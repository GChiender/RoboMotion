"""Build an offline evidence catalog. Include the old control traces for reproducibility."""
from contextlib import closing
from pathlib import Path
import sys,sqlite3
from s2r_settle.catalog import sha,put,table,relative,check,require
TREES=list(map(Path,['原厂策略闭环/收尾对齐01','原厂策略闭环/起动区间01','视觉/在线余转01',
                     '视觉/跨步复核01','视觉/转向约束01','视觉/到位策略01','视觉/停车定位01']))
SIZES=[523,39,37,3044,28,3504,3360]
PREFIX=['stop','clock','stream','patrol','camera','history','old']
KEYS={'对照/地图':'layouts','对照/汇总':'scores','对照/成对':'pairs','对照/共同点':'shared','对照/跨步':'lags',
      '核验/任务':'runs','核验/逐步':'steps','核验/判定':'arrivals','核验/恢复':'resume','核验/回执':'acks',
      '核验/决策':'actions','核验/点检':'receipts','停车/停车':'holds','停车/过程':'dwell','余转互换/互换':'switch',
      '任务/新图设计':'fresh','任务/留一图':'fold','时序峰值':'timing','四格对照':'contrast','逐拍差分':'diff',
      '复验':'review','复验回放':'replay','逐轴':'axes','余转输入':'clocks','轮腿/余转':'tail','D2/逐侧':'d2',
      'D1/逐侧':'d1','复核/任务':'previous','逐图三组':'original'}
KEYS.update({'分支/收尾':'turns','分支/逐轴':'axes','分支/分窗':'errors','分支/过渡':'ramps',
             '时间链/causal':'frames','调度复核':'dispatch','邻域/试算':'grid','邻域/互验':'swap',
             '配对':'pairs','实机边沿':'edges','重合区间':'ranges','单轴去除':'remove','延迟网格':'delay',
             '收尾对照':'turns','交叉检查':'both'})
def run(root,db):
    require(not db.exists() and not db.is_symlink(),'new target required')
    src=[];artifacts=[];fields=[]
    with closing(sqlite3.connect(db)) as con,con:
        for d,prefix,size in zip(TREES,PREFIX,SIZES,strict=True):
            folder=root/d
            verified=check(folder)
            verified[folder/'SHA256SUMS']=sha(folder/'SHA256SUMS')
            require(len(verified)==size,'coverage')
            for f,digest in sorted(verified.items()):
                rel=f.relative_to(root).as_posix()
                artifacts.append(dict(path=rel,groupset=prefix,bytes=f.stat().st_size,sha256=digest))
                if f.suffix!='.csv':continue
                tag=f.relative_to(folder).with_suffix('').as_posix()
                relation=prefix+'_'+KEYS.get(tag,'data%03d'%len(src))
                count,headers=table(con,f,relation)
                src.append(dict(path=rel,table_name=relation,rows=count,sha256=digest))
                fields.extend(dict(table_name=relation,field=k,origin=v) for k,v in headers.items())
        for name,rows in [('sources',src),('files',artifacts),('fields',fields)]:put(con,name,rows)
        for name,key,n in [('patrol_layouts','model,site',130),('patrol_runs','model,site,method',390),
                ('stop_dispatch','site',124),('stop_frames','camera,frame',10602),
                ('stop_errors','event,method,ms',35),('stop_axes','event,method,ms,axis',560),
                ('stop_turns','event,method',20),('stop_ramps','event,axes,lead_ms,ramp_ms',192),
                ('stop_grid','param,event',324),('stop_swap','event,method',8),
                ('stream_turns','method,event',8),('clock_pairs','scene,model,start,joint',2208),
                ('files','path',sum(SIZES)),('sources','table_name',len(src))]:
            con.execute(f'create unique index idx_{name} on {name}({key})')
            require(con.execute('select count(*) from '+name).fetchone()==(n,),name)
        views={
           'dispatch':"""select a.*,h.path as hybrid_path from stop_dispatch a join patrol_runs h
             on a.site=h.site and a.trace=h.trace and a.strict=h.strict and h.method='base' and h.model='sr9'
             join files f on f.sha256=a.trace and f.path=a.path""",
           'review':"select site,layout,reason,steps,tasks,signed from dispatch where strict=0",
           'forecasts':"""select t.event,t.batch,t.imu,t.visual,t.sr9,t.turn,t.imu_mae,t.vis_mae,
             l.increment as light,l.joint as kinematic,r.turn as replay
             from stop_turns t join stream_turns l on t.event=l.event and l.method='轻量'
             join stop_turns r on t.event=r.event and r.method='replay' where t.method='predict'""",
           'edge_times':"""select scene,joint,model,actual_lower_ms,actual_delay_ms,sim_lower_ms,
              sim_delay_ms,low_ms,high_ms,whole_ok,actual_status,sim_status from clock_pairs
              where scene in ('C160_walk','C396_walk') and model in ('sr9','common5') and start=2000""",
           'image_clock':"""select camera,count(*) frames,max(age_ns)/1000000.0 max_ms,
              sum(old_imu_minus_frame_ns>0) later,sum(source!='raw_imu') secondary from stop_frames group by camera""",
           'axes_200ms':"""select event,axis,unit,rmse,worst from stop_axes where method='predict' and ms=200"""}
        for name,sql in views.items():con.execute('create view '+name+' as '+sql)
        for query,result in [('select count(*),count(distinct map_sha),sum(strict),sum(acks),sum(signed) from dispatch',
                              (124,124,117,2667,363)),
                 ('select count(*) from review',(7,)),('select count(*) from forecasts',(4,)),
                 ('select count(*) from edge_times',(64,)),('select count(*) from axes_200ms',(64,)),
                 ('select sum(frames),sum(later),sum(secondary) from image_clock',(10602,5469,2)),
                 ('select count(*) from stop_frames where age_ns<0 or age_ns>10000000 or host_lead_ns<0 or board_ns-imu_board_ns!=age_ns',(0,)),
                 ('select sum(unstable),sum(unstable*(ramp_ms=200)) from stop_ramps',(2,0)),
                 ('pragma integrity_check',('ok',))]:
            require(con.execute(query).fetchone()==result,query)
    print(dict(tables=len(src)+3,views=len(views),records=sum(r['rows'] for r in src),files=len(artifacts),sha256=sha(db)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
