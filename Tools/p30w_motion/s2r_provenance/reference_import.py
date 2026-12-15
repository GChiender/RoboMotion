"""Import offline position events next to an existing frame-to-IMU index. No actuator API."""
from pathlib import Path
import json,csv,hashlib,math,argparse
from collections import Counter
from bisect import bisect_right
from .reference import Source,ERROR
from .reference_clock import Clock
from .reference_join import join,gap_bound

def need(ok,msg):
    if not ok:raise ValueError(msg)

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        need(rd.fieldnames and len(set(rd.fieldnames))==len(rd.fieldnames),'duplicate field')
        rows=list(rd)
        need(all(None not in x and None not in x.values() for x in rows),'bad cells')
        return rows

def save(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)

def dump(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)

def key(r):
    return r['camera'],int(r['epoch']),int(r['sequence'])

def frames(session,manifest,index):
    hashes={k:v for v,k in (x.split('  ',1) for x in manifest.read_text().splitlines())}
    def path(rel):
        f=session/rel
        need(not f.is_symlink() and f.resolve().is_relative_to(session.resolve()) and
             digest(f)==hashes['./'+rel],'capture hash')
        return f
    header=json.loads(path('session.json').read_text())
    need(header['source_kind']=='real' and header['device']=='P30W-C0-HW0D3','wrong device')
    mapped={};previous={};cache={}
    for row in table(index):
        c,epoch,seq=k=key(row)
        file=Path(row['mjpg_file'])
        need(c in ('video0','video2') and file.parent==Path(c) and file.suffix=='.mjpg' and
             file.stem.isdigit() and k not in mapped,'frame identity')
        rel='同步影像/'+file.with_suffix('.jsonl').as_posix()
        if rel not in cache:
            records=[json.loads(t) for t in path(rel).read_text().splitlines()]
            cache[rel]={(r['epoch'],r['sequence']):r for r in records}
            need(len(records)==len(cache[rel]),'duplicate frame')
        a=cache[rel][epoch,seq]
        t,h,err=a['board_unix_ns'],a['host_rx_mono_ns'],a['clock_uncertainty_ns']
        need(all(a[f]==int(row[f]) for f in ('board_unix_ns','offset_bytes','length_bytes'))
            and a['v4l2_mono_ns']+a['clock_offset_ns']==t and err>=0,'frame binding')
        if c in previous:
            last=previous[c]
            need(epoch==last[0] and seq==last[1]+1 and t>last[2] and h>last[3] and a['boot_id']==last[4],'stream reset')
        previous[c]=(epoch,seq,t,h,a['boot_id'])
        imu=int(row['imu_board_ns']) if row['imu_board_ns'] else None
        if imu is not None:need(imu-t==int(row['imu_minus_frame_ns']),'IMU binding')
        mapped[k]=dict(camera=c,epoch=epoch,sequence=seq,board_unix_ns=t,host_rx_mono_ns=h,
            pts_ns=a['v4l2_mono_ns'],clock_error_ns=err,imu_board_ns=imu,imu_index_status=row['status'],
            imu_shard=row['raw_file'],imu_line=row['line_1based'])
    need(len(previous)==2 and len({r[4] for r in previous.values()})==1,'incomplete pair')
    expected={k[2:] for k in hashes if k.startswith(('./同步影像/video0/','./同步影像/video2/'))
              and k.endswith('.jsonl') and Path(k).stem.isdigit()}
    need(set(cache)==expected,'incomplete metadata')
    need(sum(len(x) for x in cache.values())==len(mapped),'incomplete index')
    return header,previous['video0'][4],mapped

def clocks(bundle,meta):
    raw=table(bundle/'sync.csv')
    need({row['clock'] for row in raw}=={'source','board'},'clock domains')
    def create(name):
        return Clock([tuple(int(r[k]) for k in ('clock_ns','host_earliest_ns','host_latest_ns','known_ns'))
                     for r in raw if r['clock']==name],meta[name+'_ppm'])
    return create('source'),create('board')

def updates(rows,source,error):
    out=[];guard=Source()
    fault=None;prior_send=None
    for r in rows:
        s,t,g,x,h=[int(r[k]) for k in ('seq','sample_ns','generated_ns','send_ns','host_rx_mono_ns')]
        xyh=[float(r[k]) for k in ('x_m','y_m','yaw_deg')]
        need(not out or h>out[-1]['rx'],'receipt order')
        stamp=u=None
        if not fault:
            try:
                stamp,err=source.project(t,h)
                gen,e=source.project(g,h)
                sent,se=source.project(x,h)
                u=max(err,e)+error
                if r['valid']!='1' or not all(map(math.isfinite,xyh)):fault='invalid_pose'
                elif out and t<=out[-1]['sample_ns']:fault='frozen_sample'
                elif out and g<=out[-1]['generated_ns']:fault='frozen_generation'
                elif not t<=g<=x or sent+se>h or (prior_send is not None and x<=prior_send):fault='send_order'
                else:fault=guard.step(h,s,stamp,gen,h,u)
            except ValueError as why:fault=str(why)
        prior_send=x
        out.append(dict(seq=s,sample_ns=t,generated_ns=g,send_ns=x,rx=h,t=stamp,error=u,
                        x_m=xyh[0],y_m=xyh[1],yaw_deg=xyh[2],issue=fault))
    return out

def match(row,ext,events,board,meta):
    rx=row['host_rx_mono_ns']
    result=dict(exposure_board_ns=None,host_sample_ns=None,uncertainty_ns=None,seq=None,
                lag_ns=None,lag_upper_ns=None,imu_bound_ns=None,issue=None)
    def end(status):
        return dict(result,issue=status or 'bounded')
    if ext is None:return end('missing_exposure')
    stamp,ex=int(ext['exposure_board_ns']),int(ext['error_ns'])
    need(int(ext['board_unix_ns'])==row['board_unix_ns'] and ex>=0,'exposure identity')
    result['exposure_board_ns']=stamp
    if row['imu_board_ns'] is None:return end('missing_imu')
    if row['imu_index_status']!='matched':return end('imu_unverified')
    result['imu_bound_ns']=abs(row['imu_board_ns']-stamp)+ex+meta['imu_error_ns']
    if result['imu_bound_ns']>ERROR:return end('imu_delta')
    try:target,u=board.project(stamp,rx)
    except ValueError as why:return end(str(why))
    u+=ex
    result.update(host_sample_ns=target,uncertainty_ns=u)
    if u>ERROR:return end('clock_uncertain')
    if target+u>rx:return end('future_frame')
    if rx-target+u>250_000_000:return end('frame_stale')
    i=bisect_right(events,rx,key=lambda x:x['rx'])
    if not i:return end('missing')
    last=events[i-1]
    if last['issue']:return end(last['issue'])
    if rx-last['t']+last['error']>150_000_000:return end('stale')
    chosen,why=join(rx,target,u,events)
    if chosen is not None:
        p=events[chosen-events[0]['seq']]
        result.update(seq=chosen,lag_ns=target-p['t'],lag_upper_ns=target+u-p['t']+p['error'])
    return end(why)

def process(session,manifest,index,out,bundle=None):
    header,boot,mapped=frames(session,manifest,index)
    info=dict(device=header['device'],capture_id=header['capture_id'],board_boot_id=boot,
              host_boot_id=header['boot_id'],manifest_sha256=digest(manifest),index_sha256=digest(index))
    events=[];kind='missing';exposures={}
    if bundle:
        meta=json.loads((bundle/'evidence.json').read_text())
        kind=meta['kind']
        need(kind in ('recorded','synthetic') and meta['source_epoch'] and
             all(meta[k]==v for k,v in info.items()),'bundle binding')
        for tag in ('imu_error_ns','source_error_ns'):
            need(type(meta[tag])==int and meta[tag]>=0,'uncertainty')
        files=['updates.csv','sync.csv','exposure.csv','calibration.txt']
        for f in files:
            p=bundle/f
            need(not p.is_symlink() and p.stat().st_size>0 and digest(p)==meta['sha256'][f],'proof changed')
        source,board=clocks(bundle,meta)
        events=updates(table(bundle/'updates.csv'),source,meta['source_error_ns'])
        for e in table(bundle/'exposure.csv'):
            k=key(e)
            need(k in mapped and k not in exposures,'exposure duplicate')
            exposures[k]=e
        info.update(evidence_sha256=digest(bundle/'evidence.json'),source_epoch=meta['source_epoch'])
    results=[]
    for k,row in mapped.items():
        extras=match(row,exposures.get(k),events,board,meta) if bundle else dict(issue='missing_reference')
        results.append(dict(**row,**extras,kind=kind))
    limits=[]
    for camera in ('video0','video2'):
        items=[r for r in results if r['camera']==camera]
        for ppm in [0,50,100,500]:
            for first in (0,1):
                rows=[(r['board_unix_ns'],r['host_rx_mono_ns'],r['clock_error_ns']) for r in items[first:]]
                bound,i,j=gap_bound(rows,ppm)
                limits.append(dict(camera=camera,ppm=ppm,excluded_head=first,max_latency_lower_ns=bound,
                    seq_i=items[i+first]['sequence'] if i is not None else None,
                    seq_j=items[j+first]['sequence'] if j is not None else None))
    counts=Counter(x['issue'] for x in results)
    info.update(kind=kind,counts=dict(counts),frames=len(results),events=len(events),
                real_bounded=counts['bounded'] if kind=='recorded' else 0,verified_position_truth=False)
    out.mkdir()
    save(out/'frames.csv',results);save(out/'bounds.csv',limits)
    if events:save(out/'events.csv',events)
    dump(out/'summary.json',info)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('session','manifest','index','out'):p.add_argument(name,type=Path)
    p.add_argument('--bundle',type=Path)
    print(process(**vars(p.parse_args())))
