from pathlib import Path
import sys
src,dst=map(Path,sys.argv[1:])
py=(src/'view.py').read_text().replace('MOTION,sha','MOTION,PRIOR,sha')
a=py.index("    base=folder/")
b=py.index("        h=load(p/",a)
py=py[:a]+"""    maps=load(folder/'视场/45/normal/normal/bounded/地图.json')
    maps.update(load(folder/'新图/地图.json'))
    tasks=[]
    for r in read(root/PRIOR/'路线审核/任务.csv'):
        if r['model']=='sr9' and r['deg']=='45':
            tasks.append((r,'standard',root/PRIOR/'双向对照'))
    for group,method in [('视场','lens'),('阻尼','drag'),('扩测','drag'),('新图',None)]:
        for r in read(folder/(group+'复核/任务.csv')):
            tasks.append((r,method or r['method'],folder/group if method else folder/group/r['method']))
    labels=['standard','lens','drag']
    lookup={v['site']:v for v in read(folder/'逐图三组.csv')}
    items=[]
    for r,method,base in tasks:
        pair=lookup[r['site']]
        require(pair[method+'_trace']==r['trace'] and pair[method]==r['strict'] and pair[method+'_reason']==r['reason'],'group')
        place=maps[r['site']]
        p=base/'45/normal'/relative(r['source'])
"""+py[b:]
py=py.replace("angle=int(r['deg'])","angle=labels.index(method),method=method").replace("len(maps)==70 and len(items)==148","len(maps)==80 and len(items)==len({(e['site'],e['method']) for e in items})==240")
(dst/'view.py').write_text(py)
s=(src/'view.html').read_text().replace('70 个环境对照','80 个环境对照').replace('1140px','1440px').replace('grid-template-columns:1fr 1fr','grid-template-columns:repeat(3,1fr)').replace('max-width:730px','max-width:1080px')
s=s[:s.index('<h1>')]+"""<h1>停车视场与低速阻尼，哪一种能帮助返航？</h1>
<p class="intro">既有 70 图完成数　基准 <strong>63</strong>　扩大视场 <strong>64</strong>　附加阻尼 <strong>64</strong>　｜　10 张新增布局三组均完成。全部使用 SR9。</p>
<nav>
<div class="nav"><label for="site">巡检环境</label><select id="site" aria-label="选择环境"></select><b id="size"></b></div>
<div class="choose">
<button data-id="P42">P42　两组改善</button><button data-id="P19">P19　位移保护</button><button data-id="P82">P82　新增拒绝</button>
<button data-id="P04">P04　回摆</button><button data-id="P11">P11　时序耗尽</button><button data-id="P46">P46　未签收</button>
<button data-id="P93">P93　调音室</button><button data-id="P98">P98　存取站</button></div>
<p id="note"></p>
</nav>
<div class="grid"><section id="zero" class="panel"></section><section id="angle" class="panel"></section><section id="drag" class="panel"></section></div>
""" +s[s.index('<div class="timing">'):]
s=s.replace('fit1 仅补测四张图。','基准与阻尼组使用 110° 斜向双向深度，视场组使用 150° 等角采样。').replace('圆点为最近一拍的机身中心','圆点为最近一个轨迹采样点')
a=s.index('const notes=')
b=s.index(" const seek=",a)
s=s[:a]+"""const notes={
P42:'基准在 131.88 秒触发位移保护。扩大视场降低估计的不确定性，附加阻尼改变了实际轨迹。',
P19:'扩大视场把触发推迟了 200 毫秒，仍未能返航。附加阻尼组完成。',
P82:'附加阻尼组到位航向上界 5.24°，超过 5° 门限。其他两组完成。',
P04:'三组都发生停车后回摆。附加阻尼组先未通过到位复核。',
P11:'图像时序已用尽。保留缺失，没有补帧。',
P46:'点检与签收分开统计。拍到照片后到位核验可能仍被否决。'}
let current=[],scene,splitAt
const ids=['zero','angle','drag']
function pick(site){
 el('site').value=site;scene=maps[site]
 current=runs.filter(r=>r.site===site).sort((a,b)=>a.angle-b.angle)
 el('size').textContent=(+site.slice(1)>=91?'新增布局':'既有布局')+'　'+scene.size.join(' × ')+' m'
 el('note').textContent=notes[site]||scene.challenge
"""+s[b:]
s=s.replace("r.angle?'#007d72':'#35638f'","['#35638f','#007d72','#755299'][r.angle]").replace("(r.angle?'斜向 45°':'原方向 0°')","['基准 · 110°','扩大视场 · 150°','附加阻尼 · 110°'][r.angle]").replace("el(i?'angle':'zero')","el(ids[i])").replace("Object.keys(maps).sort()","Object.keys(maps).sort((a,b)=>+a.slice(1)-b.slice(1))").replace(";el('model').onchange=()=>pick(el('site').value,el('model').value)","").replace("pick('P24')","pick('P42')")
(dst/'view.html').write_text(s)
