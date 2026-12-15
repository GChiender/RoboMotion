"""Independent re-read of paired tables after physical scoring. No re-simulation."""
from collections import defaultdict,Counter
from pathlib import Path
import sys,math
from s2r_drift import yaw_audit as a
from s2r_drift.yaw import sha,load,require
from s2r_dispatch.collate import read

def identifier(row):return tuple(row[k] for k in ('site','surface','model','case'))

def run(out):
    pairs=read(out/'配对.csv');tasks=read(out/'任务.csv')
    mode=load(out/'迁移冻结.json')['candidate']
    require(len(pairs)==len({identifier(x) for x in pairs})==76 and len(tasks)==152,'counts')
    records={(*identifier(x),x['arm']):x for x in tasks}
    require(len(records)==152,'unique histories')
    keys=Counter()
    for row in read(out/'逐拍修正.csv'):
        keys[identifier(row)]+=1
        require(.024<float(row['along_mm'])*.001<.2 and abs(float(row['error_deg']))>1
                and abs(float(row['now_w']))<=.65 and row['permitted']=='1','corrected')
    positions={};receipts=defaultdict(list)
    for row in read(out/'余量.csv'):
        k=identifier(row)+(row['arm'],int(row['step']))
        require(k not in positions,'duplicate step')
        positions[k]=row
        if row['signed']=='1':require(float(row['left_deg'])>=0 and float(row['left_mm'])>=0,'fit')
    for kind in ['到位','恢复']:
        for row in read(out/(kind+'.csv')):
            k=(*identifier(row),row['arm'])
            receipts[k].append(row)
            if kind=='到位':
                signed=positions[k+(int(row['step'])+1,)]
                require(row['ms']==signed['ms'] and signed['signed']=='1' and int(row['samples'])==1001,'receipt')
            else:
                require(int(row['samples'])==5001 and int(row['clear_ms'])>=2000,'restart')
    for pair in pairs:
        k=identifier(pair)
        require(keys[k]==int(pair['frames']) and int(pair['triggered'])==int(keys[k]>0),'exposure')
        for arm,label in [('prior','prior'),(mode,'now')]:
            data=records[k+(arm,)]
            checks=receipts[k+(arm,)]
            require(int(data['acks'])+int(data['resumes'])==len(checks),'feedback')
            if pair[label]=='1':
                require(all(r['strict']=='1' and r.get('observed','1')=='1' for r in checks),'strict')
                if pair['case']=='normal':require(data['acks']==data['tasks'] and data['points']=='3','3 points')
                else:require(not data['returned']=='1' and data['loss_ok']=='1','safe refusal')
    print('paired records',len(records),'motions',sum(keys.values()),'exposed cases',len(keys))
    for group in ('main','extra','new','fault'):
        g=[p for p in pairs if p['group']==group]
        print(group,len(g),{k:sum(int(p[k]) for p in g) for k in ('prior','now','triggered','shared','better',
                    'worse','lost','gained','prior_rebound','new_rebound')})
        for field in ('prior_min_deg','new_min_deg','min_delta_deg'):
            vals=[(float(p[field]),identifier(p))for p in g if p[field]]
            if vals:print(field,min(vals))
    for arm in ('prior',mode):
        part=[v for v in tasks if v['arm']==arm]
        print(arm,{k:sum(int(x[k])for x in part)for k in ('bad','acks','resumes','points','over_steps','end_ms','rebound')})
        print('clearance',min(float(v['min_clearance_m'])for v in part),'torque',max(float(v['peak_nm'])for v in part))
        for kind in ('到位','恢复'):
            rows=[r for r in read(out/(kind+'.csv'))if r['arm']==arm]
            print(kind,len(rows),[max(float(x.get(k)or 0)for x in rows)for k in ['speed_full_mm_s','xyz','mm_full','deg_full']])
    print('P84',[(r['arm'],r['step'],r['ms'],r['left_deg'])for r in positions.values() if identifier(r)==('P84','D','sr9','normal') and int(r['step'])in(11,12)])
    print('all tables OK')

if __name__=='__main__':run(Path(sys.argv[1]))
