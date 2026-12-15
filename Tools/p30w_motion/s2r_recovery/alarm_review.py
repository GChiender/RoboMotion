"""Join sealed V10 decisions, raw checksums, historical labels and image evidence. No permit API."""
from pathlib import Path
import csv,sys,json,gzip
from collections import Counter
from .alarm_sample import ROOT,read,digest,require,choose,SOURCE
from .alarm_content import flags,intervals,verify,split,evidence,group
from s2r_rgb.fresh import CAMS,V,LOCK

BASE=V.parent
FILES={ROOT/'replay/gpu.jsonl':'66ba5b0bed878dc2dea600b3f7ab1052bb0d367982be3f4d01372c7362b59e1f',
 ROOT/'replay/pairs.jsonl':'87b535661d17b3f02528a742586d63ca2248be3c4044033e70251b373df0cf8a',
 ROOT/'replay/launch.json':'6b929025651e860f3321c3640114370538aff9c32cee462445be48ef0f66eaeb',
 ROOT/'delivery/full.jsonl':'a6592cd1ef73135bd1d1210f919cdf1cf4f14920f705c0f7767f4fee1efeb671',
 V/'predictions.jsonl.gz':'770a5280a47728896a92acd5faa66914a4d067e015c7a9a8ad3892246bdf2b38',
 V/'verified.json':LOCK,
 BASE/'eval/labels.jsonl':'0142aef1ada102ab6489a3aafd05078a501bf319ee56e09e9025df46859cadd8',
 BASE/'v6/restart_review/labels.jsonl':'62e0d05e8e7a8e8efa021ba5757aa1424e5e65d52a5549546638da050068270d',
 BASE/'protocol.json':'5940e4ad76d64aa99f47af916cbc6abd0b32445de7c53b08a0338573a286bdbd',
 BASE/'fit_sources.json':'436fe062408bf3f163ac4ba31ca747db8f8b169c6178b0af8ccab9f78f3d68ec',
 BASE/'labels/train.jsonl':'e77cb6aadee0b1c2cf9ba0ce6738c2716a25ddcd11c4687fbe1249153bc797f0',
 BASE/'v7/B.fit.json':'3eaf037da8492796765460b34ca60edc5dcad7ca589cc7e981d5656a9ec36e4f',
 BASE/'v6/pipeline.py':'3e7678605bbdab1e257acf398b22c778f42a40ea28db872266cb992b45f0f465',
 BASE/'v6/obstacle.py':'79a36d43117a79e0e6ac030047f3213ea6a218bdfacdc92eb4849af22a8260e0',
 BASE/'v9/static9.py':'666b05efc44247a970926211a0fb438fcbcb14bddc97f9ddcbc1c7572d82715b'}

def save(path,rows):
    with path.open('x',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def get(p):return json.loads(p.read_text())
def key(r):return r['camera'],r['segment'],r['idx']

def compare(lab,hashes,boots):
    labels={};rows=[];stats={}
    with gzip.open(V/'predictions.jsonl.gz') as f:
        pred=list(map(json.loads,f))
    mp={r['sha256']:r for r in pred}
    require(len(mp)==len(pred)==4222 and not hashes&mp.keys(),'prediction overlap')
    for tag,file in [('eval',BASE/'eval/labels.jsonl'),('supplement',BASE/'v6/restart_review/labels.jsonl')]:
        c=Counter()
        for anno in read(file):
            sha=anno['sha256'];x=mp[sha];v=x['V10']
            require(key(anno)==key(x) and sha not in labels,'label/scene')
            labels[sha]=anno
            scene=v['scene'];on=scene['kind']=='obstacle'
            bare=on and scene['bbox_xyxy'] is None
            truth=anno['obstacle'];uniform=lab[sha]
            require(isinstance(truth,bool) and (not on or v['alarm']),'static output')
            c.update(frames=1,positive=int(truth),predicted=int(on),tp=int(on and truth),fp=int(on and not truth),fn=int(not on and truth),
                     tp_no_box=int(bare and truth),fp_no_box=int(bare and not truth),same_boot=int(x['boot_id'] in boots),
                     tp_uniform_no_box=int(bare and uniform and truth),fp_uniform_no_box=int(bare and uniform and not truth),
                     clear=int(bool(anno.get('clear'))),clear_alarm=int(bool(anno.get('clear')) and v['alarm']))
            rows.append(dict(subset=tag,camera=x['camera'],segment=x['segment'],idx=x['idx'],seq=x['sequence'],sha256=sha,
                same_boot=int(x['boot_id'] in boots),label=int(truth),pred=int(on),score=scene['score'],no_box=int(bare),uniform=uniform,
                alarm=int(v['alarm'])))
        stats[tag]=dict(c)
    require(set(lab)==hashes|set(labels),'raw colour coverage')
    return rows,stats

def training(hashes):
    protocol=get(BASE/'protocol.json')
    require(protocol['session']==SOURCE.name and get(BASE/'v7/B.fit.json')['files']['fit_sources.json']==FILES[BASE/'fit_sources.json'],'fit origin')
    matched=[]
    for f,l in zip(get(BASE/'fit_sources.json')['new'],read(BASE/'labels/train.jsonl'),strict=True):
        require(key(f)==key(l),'training key')
        if f['sha256'] in hashes:
            matched.append(dict(camera=f['camera'],sequence=f['sequence'],segment=f['segment'],idx=f['idx'],
               sha256=f['sha256'],use=int(f['use']),obstacle=l['obstacle']))
    return matched,protocol

def samples(probe,raw,lab,pairs):
    p=get(probe)
    require(p['lock']==LOCK and p['source']==digest(Path(__file__).with_name('alarm_sample.py')),'sample setup')
    rows=[];result={}
    must=[(i,j) for i in choose(raw) for j in range(2)]
    for (i,j),v in zip(must,p['table'],strict=True):
        m=pairs[i][j]
        verify(v['seq'],CAMS[j],m,v)
        require(v['midpoint']==(i%200==100) and v['pts']==m['pts'] and not v['fallback'] and
                v['alarm'] and v['reference']==raw[i]['views'][j]['full']['kind']=='obstacle','static branch')
        q=evidence(v['prob'],v['floor'],v['box'],v['alarm'])
        require(q==v['evidence'] and v['floor']==sum(b.count('1') for b in v['mask']),'mask')
        rows.append(dict(seq=v['seq'],camera=v['camera'],pts=v['pts'],sha256=v['sha256'],
             sampling='grid' if v['midpoint'] else 'near',score=v['prob'],floor_cells=v['floor'],detected_box=int(v['box'] is not None),
             evidence=q,uniform=lab[v['sha256']],obstacle=int(v['alarm'])))
    for g in ('grid','near'):
        x=[r for r in rows if r['sampling']==g]
        result[g]=dict(views=len(x),min_prob=min(r['score'] for r in x),max_prob=max(r['score'] for r in x),
                      box=sum(r['detected_box'] for r in x),uniform=sum(r['uniform'] for r in x),
                      fully_floor=sum(r['floor_cells']==126 for r in x),zero_floor=sum(r['floor_cells']==0 for r in x))
    return rows,result

def run(src,dest):
    sources={**FILES,src/'lab.csv':'5c91ecab6ff6b055f335d59e0ff7e0e1e323f11d119546a21d3f0ed428ac114b',
            src/'sample.json':'6a76d595d24f8c6fc8c56268b0dd91b084ed7cbf846372e87e6b8d114dce513a'}
    for f,h in sources.items():require(digest(f)==h,'frozen input '+str(f))
    launch=get(ROOT/'replay/launch.json')
    require(launch['model']['frozen']==LOCK and launch['pairs']==FILES[ROOT/'replay/pairs.jsonl'],'launch')
    with (src/'lab.csv').open() as fp:lab={r['sha256']:int(r['uniform']) for r in csv.DictReader(fp)}
    raw=read(ROOT/'replay/gpu.jsonl')
    pairs=read(ROOT/'replay/pairs.jsonl')
    deliv=read(ROOT/'delivery/full.jsonl')
    hashes={m['sha256'] for pair in pairs for m in pair}
    boots={m['boot_id'] for pair in pairs for m in pair}
    require(len(hashes)==12800 and len(boots)==1,'source')
    match,proto=training(hashes)
    fit={f['sha256']:f for f in match}
    compare_rows,ref=compare(lab,hashes,boots)
    sample_rows,probe=samples(src/'sample.json',raw,lab,pairs)
    stats=Counter();counts=[Counter(),Counter()];views=[];events=[];pairs_out=[]
    for i,(r,pair,d) in enumerate(zip(raw,pairs,deliv,strict=True)):
        k=r['seq']
        require(k==11099+i==d['source_seq'] and d['seq']==i and r['done']==d['ready_ns'],'timeline')
        vector=[];uniform=[];pre=[];people=[]
        for j,(cam,m,v,z) in enumerate(zip(CAMS,pair,r['views'],d['views'],strict=True)):
            verify(k,cam,m,v);verify(k,cam,m,z)
            require(split(m['segment'],proto)=='train' and m['pts']==m['v4l2_mono_ns']/1e9,'source split')
            a,b=v['first'],v['full']
            first,bits=flags(a),flags(b)
            require(all(z[key]==b[key] for key in ('alarm','near','uncertain')) and
                    b['people']==len(b['occupancy']) and bool(b['near'])==bool(bits&4) and
                    bool(b['uncertain'])==bool(bits&2),'alarm')
            f=lab[m['sha256']]
            pre.append(first);vector.append(bits);uniform.append(f);people.append(b['people'])
            counts[j].update(static=int(bits&1),first_static=int(first&1),people=int(b['people']>0),first_risk=int(first>1),near=int(bool(bits&4)),
                             uncertain=int(bool(bits&2)),risk=int(bits>1),only_static=int(bits==1),uniform=f)
            views.append(dict(camera=cam,seq=k,segment=m['segment'],idx=m['idx'],v4l2_mono_ns=m['v4l2_mono_ns'],pts=m['pts'],
                offset=m['offset_bytes'],length=m['length_bytes'],sha256=m['sha256'],first_bits=first,full_bits=bits,
                people=b['people'],near=b['near'],uncertain=b['uncertain'],kind=b['kind'],alarm=int(b['alarm']),
                uniform=f,bucket=group(bits,f),fit_match=int(m['sha256'] in fit)))
        y,x=vector
        risk=bool((y|x)&6);near=bool((y|x)&4);early=bool((pre[0]|pre[1])&6)
        require(d['alarm']==bool(y|x) and risk==d['people_risk'],'pair alarm')
        stats.update(pairs=1,static_both=int(y&x&1),first_static_both=int(pre[0]&pre[1]&1),risk=int(risk),near=int(near),
                     risk_both=int(y>1 and x>1),people=int(any(people)),first_risk=int(early),risk_added=int(risk and not early),
                     risk_lost=int(early and not risk),uniform_both=int(all(uniform)),uniform_neither=int(not any(uniform)))
        pairs_out.append(dict(seq=k,v4l2_ns=max(m['v4l2_mono_ns'] for m in pair),rear=y,front=x,
                 risk=int(risk),near=int(near),alarm=int(d['alarm']),uniform_both=int(all(uniform)),
                 pair_label=group(y|x,all(uniform))))
    for label,fields in [('alarm',['alarm']),('near',['near']),('risk',['risk']),('texture',['uniform_both']),('review',['rear','front','pair_label'])]:
        sequence=[tuple(v[k] for k in fields) for v in pairs_out]
        blocks=intervals(sequence)
        require([v for start,end,v in blocks for _ in range(end-start+1)]==sequence,'lossy grouping')
        for start,end,v in blocks:
            a,b=pairs_out[start],pairs_out[end]
            events.append(dict(series=label,first=a['seq'],last=b['seq'],count=end-start+1,
               span_ms=(b['v4l2_ns']-a['v4l2_ns'])/1e6,value='|'.join(map(str,v))))
    results=dict(pairs=stats,cameras=dict(zip(CAMS,counts)),fit=len(match),sample=probe,reference=ref,
              groups=dict(Counter(r['pair_label'] for r in pairs_out)),runs=dict(Counter(r['series'] for r in events)))
    dest.mkdir()
    for name,table in [('分帧',views),('双路',pairs_out),('连续段',events),('拟合重叠',match),('历史标注',compare_rows),('抽样',sample_rows)]:
        save(dest/(name+'.csv'),table)
    for name,what in [('统计',results),('来源',{f.name if f.parent==src else str(f):h for f,h in sources.items()})]:
        with (dest/(name+'.json')).open('x') as fp:json.dump(what,fp,indent=2,ensure_ascii=False)
    print(json.dumps(results,ensure_ascii=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
