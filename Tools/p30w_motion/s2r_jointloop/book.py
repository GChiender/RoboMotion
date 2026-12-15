"""One static, searchable document. Only the 96 integrated flat-floor trials appear."""
from pathlib import Path
import sys
import numpy as np
from html import escape
from s2r_traction.atlas import HEAD,render,read,load,require,Audit,sha,scenes,extra,unseen,layouts,verify


def check(rows,n):
    require(len(rows)==2*n and len(set(x['geometry'] for x in rows))==n,'geometry count')
    for j in range(n):
        a,b=rows[2*j:2*j+2]
        require(a['layout']==b['layout']==f'P{j+1:02}' and a['geometry']==b['geometry'] and
                (a['model'],b['model'])==('sr9','fit1'),'pair')


def run(folder,out):
    plans=scenes()+extra()+unseen()+layouts()
    rows=read(folder/'48图双模型.csv')
    check(rows,48)
    require([s['geometry'] for s in verify(plans[42:])]==[x['geometry'] for x in rows[::2]],'layout')
    trials={r['run']:r for r in read(folder/'路径复查/逐圈.csv')}
    replies={(r['name'],r['ms']):r for r in read(folder/'复核/回执.csv')}
    alt={r['name']:r for r in read(folder/'整圈制动/成对.csv')}
    content=[HEAD.split('<h1>')[0].replace('P30W 巡检轨迹图册','双模型巡检 · 48 种环境'),"""
    <h1>48 种环境 · 双模型巡检</h1>
    <p>选编号查看同一路线的两次完整仿真，展开卡片可逐步核对回执。H 为出发与返回点，1 至 3 为取证顺序，青线为机身中心轨迹。</p>
    <small>96 圈平地 · 288 次点检 · 2,270 条回执　｜　虚拟双摄和定位、合成面板。每 0.4 秒取一个轨迹点，按 50 Hz 原始物理状态验收。最小净距按底盘平面外接圆估算。图上停稳时间从横穿开始计，实录视觉尚不能连续放行。</small>
    <nav>"""]
    content.extend(f'<a href="#{s["id"]}" title="{escape(s["name"])}">{s["id"]}</a>' for s in plans)
    content.append('</nav>')
    total=0
    for i,s in enumerate(plans):
        sid=s['id']
        content.append(f'<h2 id="{sid}" style="margin:28px 0 10px">{sid}　{escape(s["name"])}　<small>{escape(s["family"])}</small></h2><div class="cards">')
        for r in rows[2*i:2*i+2]:
            trace=folder/r['path']
            run=trace.parent.name
            stats=trials[run]
            review=trace.with_name('review.json')
            require(sha(trace)==stats['trace_sha'] and sha(review)==stats['review_sha'],'archive')
            d=load(review)
            feedback=[dict(x,velocity=float(replies[run,str(x['ms'])]['m_s'])) for x in d['replies']]
            require(d['layout']==sid and d['model']==r['model'] and int(stats['valid_all'])==1,'cohort')
            meta=dict(tasks=d['tasks'],feedback=feedback,result=dict(id=sid,complete=d['reason']=='complete',
                 checks=len(d['checks']),actions=len(d['tasks']),sim_s=float(r['duration_s']),stop_ms=r['stop_ms'],
                 home_error=0))
            with np.load(trace) as f:
                meta['result']['home_error']=float(np.linalg.norm(f['plant'][-1,:2]-s['start']))
            panel='　'.join(str(q['station'])+(' 告警' if q['predicted']=='alarm' else ' 正常') for q in d['checks'])
            text=f'净距 {float(stats["gap_mm"]):.1f} mm　·　{panel}'
            note=f'未经限幅的峰值需求 {float(r["peak_nm"]):.2f} N·m'
            if run in alt:note+=f'，分两拍制动复跑 {float(alt[run]["new_peak_nm"]):.2f} N·m'
            card,item=render(dict(s,challenge=note),meta,trace,text)
            require(item['matched']==len(feedback)==int(r['ack']),'receipts')
            total+=item['matched']
            card=card.replace(f'id="{sid}"',f'id="{sid}_{r["model"]}"').replace(f'{sid}　{escape(s["name"])}',r['model'].upper())
            content.append(card)
        content.append('</div>')
    text=''.join(content)+'</main></html>'
    a=Audit();a.feed(text);a.close()
    require(total==2270 and a.svgs==96 and len(a.ids)==145 and len(a.links)==49
            and all(k.startswith('#') and k[1:] in a.ids for k in a.links),'incomplete book')
    with out.open('x') as f:f.write(text)
    print(a.svgs,total,sha(out))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
