"""Sparse archived labels only. Dual status always follows the actual pair keys."""
from collections import defaultdict,Counter
import csv,sys
from pathlib import Path
from .inputs import sha,require,jsonl,GT,PRED,judge,write

RESTART='62e0d05e8e7a8e8efa021ba5757aa1424e5e65d52a5549546638da050068270d'
EVENTS='c8dc2490039933f8c75a2fd9b8a95148a57faec46b74c4adc0000e8c09989779'
TAGS=('invalid','near','uncertain','obstacle','other_alarm','no_alarm')

def key(r):return (r['camera'],r['segment'],r['idx'])

def dual(views,field):
    if len(views)!=2 or {x['camera'] for x in views}!={'video0','video2'}:return None
    v=[x.get(field) for x in views]
    if field in ('clear','gt_clear'):
        return False if False in v else None if None in v else True
    return True if True in v else None if None in v else False

def link(box,others):
    def area(x):return max(0,x[2]-x[0])*max(0,x[3]-x[1])
    def iou(b):
        inter=area([max(box[0],b[0]),max(box[1],b[1]),min(box[2],b[2]),min(box[3],b[3])])
        return inter/max(area(b)+area(box)-inter,1.e-9)
    overlaps=[iou(b) for b in others]
    return overlaps.index(max(overlaps)) if overlaps and max(overlaps)>=.5 else None

def grade(rows):
    bins=Counter(r['verdict'] for r in rows)
    require(set(bins)<=set(TAGS),'unexpected classification')
    return dict(n=len(rows),alarm=sum(r['alarm'] for r in rows),
         linked_near=sum(r.get('link')=='near_in_lane' for r in rows),
         linked_review=sum(r.get('link')=='uncertain' for r in rows),
         obstacle=sum(r['obstacle'] for r in rows),verdict={k:bins[k] for k in TAGS})

def summarize(records):
    table=[]
    for group in ('main','restart'):
        for side in ('video0','video2','dual'):
            selected=[r for r in records if r['camera']==side and r['set']==group]
            for field,positive in ([('occupied',True),('obstacle',True),('clear',True)] if group=='main'
                                    else [('obstacle',True),('obstacle',False)]):
                rows=[r for r in selected if r['gt_'+field] is positive]
                table.append(dict(corpus=group,camera=side,label=field if positive else 'obstacle_negative',
                    **grade(rows)))
    return table

def export(source,timeline,out):
    files=[source/'eval/labels.jsonl',source/'v6/restart_review/labels.jsonl',source/'v10/predictions.jsonl.gz',timeline]
    require(list(map(sha,files))==[GT,RESTART,PRED,EVENTS],'different inputs')
    main,restart,preds,trace=map(jsonl,files)
    v10={key(p):p for p in preds}
    lookup={}
    for event in trace:
        require(event['verdict']==judge(event),'event classification')
        for cam,v in event['views'].items():
            k=key(v)
            require(k not in lookup and cam==v['camera'],'unmatched projection')
            p=v10[k]
            require(v['sequence']==p['sequence'] and v['sha256']==p['sha256'],'image source')
            r=p['V10'];occ=[a['status'] for a in r['occupancy']]
            require(v['alarm']==r['alarm'] and v['near']==occ.count('near_in_lane')
                and v['uncertain']==occ.count('uncertain') and
                v['obstacle']==(r['kind']=='obstacle' or 'obstacle' in r['alarm_reasons']),'wrong timeline view')
            lookup[k]=event
    require(len(main)==96 and len(restart)==30 and len({key(g) for g in main+restart})==126
        and len(lookup)==len(v10)==len(preds)==4222 and len(trace)==2112,'coverage')
    rows=[];pair_counts={}
    for group,labels in [('main',main),('restart',restart)]:
        batches=defaultdict(list)
        for lab in labels:
            k=key(lab);event=lookup[k];p=v10[k];r=p['V10']
            require(p['sha256']==lab['sha256'],'label SHA')
            if group=='main':
                require(p['sequence']==lab['sequence'] and lab['boot_id']==p['boot_id']
                    and lab['v4l2_mono_ns']/1.e9==p['pts'],'label clock')
            match=None
            if lab.get('occupied'):
                j=link(lab['people'][0],[person['bbox_xyxy'] for person in r['people']])
                match=r['occupancy'][j]['status'] if j is not None else 'no_link'
            view=event['views'][k[0]]
            x=dict(set=group,batch=event['batch'],camera=k[0],segment=k[1],idx=k[2],
                   pair=lab.get('pair'),gt_occupied=lab.get('occupied'),gt_obstacle=lab['obstacle'],
                   gt_clear=lab.get('clear'),alarm=view['alarm'],obstacle=r['scene']['kind']=='obstacle',
                   link=match,near=view['near'],uncertain=view['uncertain'],verdict=event['verdict'],
                   both_alarm=event['alarm'],age_ns=event['age_ns'],sync_ns=event['sync_ns'],ref=event['ref'])
            batches[event['batch']].append(x);rows.append(x)
        pair_counts[group]=dict(both=sum(len(g)==2 for g in batches.values()),single=sum(len(g)==1 for g in batches.values()))
        for b,views in batches.items():
            if len(views)!=2:continue
            e=trace[b]
            require(e['batch']==b and e['pair'] and views[0]['pair']==views[1]['pair'],'pair identity')
            gt={f:dual(views,f) for f in ('gt_occupied','gt_obstacle','gt_clear')}
            stat=next((s for s in ('near_in_lane','uncertain','outside_near_lane','no_link')
                if any(a['link']==s for a in views)),None)
            rows.append(dict(set=group,batch=b,camera='dual',segment=None,idx=None,
                pair=views[0]['pair'],**gt,alarm=e['alarm'],obstacle=any(a['obstacle'] for a in views),link=stat,
                near=e['near'],uncertain=e['uncertain'],verdict=e['verdict'],both_alarm=e['alarm'],
                age_ns=e['age_ns'],sync_ns=e['sync_ns'],ref=e['ref']))
    table=summarize(rows)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'scores.json',dict(source_hashes=dict(main=GT,restart=RESTART,predictions=PRED,timeline=EVENTS),
        code=sha(Path(__file__)),pair_counts=pair_counts,labels=126,unlabelled=4096,scores=table))
    with (out/'逐条复核.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    print(pair_counts)
    for r in table:print(*list(r.values())[:-1],list(r['verdict'].values()))
    print('occupied',[(r['pair'],r['camera'],r['link'],r['verdict']) for r in rows if r['camera']!='dual' and r['gt_occupied']])

if __name__=='__main__':export(*map(Path,sys.argv[1:]))
