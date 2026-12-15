"""Offline, standalone SVG atlas of audited simulation paths and individual results."""
from html import escape
from pathlib import Path
import sys
from profiles import rows
from verify_sites import HERE,MODELS,read,need


def route(xy,h):
    return ' '.join(f'{x:.3f},{h-y:.3f}' for x,y in xy)


def render(z,paths,nearest):
    w,h=z['size']
    s=[f'<svg role="img" aria-label="俯视布局与轨迹" viewBox="-.28 -.28 {w+.56} {h+.56}">',
       f'<rect width="{w}" height="{h}" fill="#f9faf8" stroke="#597179" stroke-width=".07"/>']
    for i in range(1,w):s.append(f'<path class="grid" d="M{i},0v{h}"/>')
    for j in range(1,h):s.append(f'<path class="grid" d="M0,{j}h{w}"/>')
    for j,(a,b,c,d,height) in enumerate(z['boxes']):
        label=z.get('objects',[f'箱体{k+1}' for k in range(len(z['boxes']))])[j]
        s.append(f'<rect x="{a}" y="{h-d}" width="{c-a}" height="{d-b}" fill="#a5b7bd" stroke="#70878e" stroke-width=".035"><title>{escape(label)} · {height} m</title></rect>')
    for m,points in paths.items():
        if points:s.append(f'<polyline class="{m}" points="{route(points,h)}"/>')
    if nearest:
        x=float(nearest['x_m']);y=h-float(nearest['y_m'])
        s.append(f'<circle cx="{x}" cy="{y}" r=".586" fill="#ca4b2422" stroke="#b43d25" stroke-width=".06"><title>净距最小位置 · {escape(nearest["model"])} · {float(nearest["at_ms"])/1000:.2f} s</title></circle>')
    for j,(x,y) in enumerate([z['start'],*z['points']]):
        c='#203947' if j else '#116C57'
        s.append(f'<circle cx="{x}" cy="{h-y}" r=".35" fill="{c}" stroke="white" stroke-width=".07"/><text x="{x}" y="{h-y+.136}" text-anchor="middle" fill="white" font-size=".39" font-weight="750">{j or "返"}</text>')
    return ''.join(s)+'</svg>'


def card(k,z,records,demand,paths,stops):
    entries=[records[k,m] for m in MODELS]
    good=all(r['passed']=='True' for r in entries)
    near=min((a for a in entries if a['checked']=='True'),key=lambda q:float(q['gap_mm']),default=None)
    alert=any(int(demand.get((k,m),{}).get('excess_steps',0)) for m in MODELS)
    fresh=k>='P65'
    name=escape(z['label']);family=escape(z['family'])
    out=[f'<article id="{k}" class="{"warn" if alert else ""}" data-kind="{"new" if fresh else "old"}" data-pass="{int(good)}" data-alert="{int(alert)}">',
         f'<header><div><b>{k}</b> · {family}</div><span>{"两版均到达" if good else "未通过"}</span></header>',
         f'<h2>{name}</h2><p>{escape(z["challenge"])}</p>',
         render(z,{m:paths[k+"_"+m] for m in MODELS if k+"_"+m in paths},near),
         f'<div class="sub">{z["size"][0]} × {z["size"][1]} 米　·　{len(z["boxes"])} 个障碍　·　北向上</div>',
         '<table><thead><tr><th>模型</th><th>路径 m</th><th>净距 mm</th><th>需求 N·m</th></tr></thead><tbody>']
    for r in entries:
        m=r['model']
        if r['checked']!='True':
            out.append(f'<tr><td>{m}</td><td colspan="3">缺少有效轨迹</td></tr>')
            continue
        q=demand[k,m]
        flag=' class="excess"' if int(q['excess_steps']) else ''
        out.append(f'<tr><td>{m.upper()}</td><td>{float(r["length_m"]):.2f}</td><td>{float(r["gap_mm"]):.1f}</td><td{flag}>{float(q["peak_nm"]):.2f}</td></tr>')
    out.append('</tbody></table>')
    for r in entries:
        if r['error']:out.append(f'<div class="bad">{r["model"]}　{escape(r["error"])}</div>')
    if alert:out.append('<div class="bad">轮端需求超过 60 N·m，执行端有独立限幅</div>')
    out.append('<details><summary>查看各站和返程误差</summary><table><thead><tr><th>模型</th><th>站点</th><th>位置 mm</th><th>航向 °</th></tr></thead><tbody>')
    for a in stops:
        label='返程' if a['stage']=='4' else a['stage']
        if not a.get('err_mm'):continue
        out.append(f'<tr><td>{a["model"]}</td><td>{label}</td><td>{float(a["err_mm"]):.1f}</td><td>{float(a["angle_deg"]):.2f}</td></tr>')
    out.append('</tbody></table>')
    if near:out.append(f'<p>最窄处位于 {near["model"]} 第 {float(near["at_ms"])/1000:.2f} 秒，靠近{near["feature"]}。</p>')
    for m in MODELS:
        q=demand.get((k,m))
        if q and q['nearest_old']:out.append(f'<p>{m} 起步与 {q["nearest_old"]} 前 {float(q["common_s"]):.2f} 秒完全相同。</p>')
    out.append(f'<small>几何散列　{z["hash"][:18]}</small></details></article>')
    return ''.join(out)


CSS="""
*{box-sizing:border-box}body{background:#eef2f1;color:#1b3641;margin:0;font:15px/1.5 "Noto Sans CJK SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1370px;margin:auto;padding:0 30px 36px}.mast{padding:32px 0 36px;background:#102f3e;color:white}
.mast main{padding-bottom:0}.stamp{letter-spacing:.16em;font-size:13px;color:#89d9cf;font-weight:700}
h1{font-size:clamp(24px,3vw,37px);margin:.3em 0 .15em;letter-spacing:.01em}.mast p{color:#d0dee4;margin:0;max-width:970px}
.numbers{display:grid;grid-template-columns:repeat(4,1fr);margin-top:26px;gap:1.1em}
.numbers div{border-top:1px solid #527380;padding-top:.65em;display:flex;flex-direction:column;font-size:13px;color:#b6cfdb}
.numbers strong{color:white;font-size:26px}.numbers div:last-child strong{color:#ffd2a8}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:20px 0 10px}
button,input,select{font:inherit;background:white;color:#123840;padding:7px 13px;border:1px solid #adc0c3;border-radius:6px}
button,select,summary{cursor:pointer}button.on{background:#1f5663;color:white;border-color:#1f5663}
label{display:inline-flex;align-items:center;gap:3px}#count{color:#50646b;margin-left:auto}
.legend{font-size:14px;margin:.4em 0 1em;color:#415d66}.legend b{font-size:15px}.legend i{font-style:normal;color:#b43d25}
.cardset{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;align-items:start}
article{background:white;box-shadow:0 1px 2px #16374414;padding:18px;border-radius:10px;border:1px solid #d6e0df}
article header{display:flex;justify-content:space-between;align-items:center;font-size:13px;color:#55737f}
header b{color:#066854;font-size:16px}header span{color:#116c57}article[data-pass="0"] span{color:#b43d25}
h2{margin:5px 0 2px;font-size:21px}article p{margin:0 0 10px;color:#47616b;font-size:14px;min-height:2.7em}
svg{width:100%;height:248px;display:block}.grid{stroke:#d7e1df;stroke-width:.014}
polyline{fill:none;stroke-width:.095;stroke-linecap:round;stroke-linejoin:round}
.sr9{stroke:#147da5;color:#147da5}.fit1{stroke:#a3510b;color:#a3510b;stroke-width:.07;stroke-dasharray:.2 .15}
body[data-model="sr9"] .fit1,body[data-model="fit1"] .sr9{display:none}
.sub,small{font-size:13px;color:#5b7077;margin:.3em 0 .65em}.sub{text-align:center}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right}th{font-size:12px;font-weight:500;color:#42636d}
td,th{padding:5px 2px;border-top:1px solid #e0e8e8}td:first-child,th:first-child{text-align:left}
td.excess,.bad{color:#9c3914;font-weight:700}.bad{background:#fff2e5;border-radius:5px;padding:6px;font-size:13px;margin:7px 0}
details{margin-top:.65em;font-size:14px}details p{margin:8px 0;min-height:auto}summary{color:#0c655b}
footer{margin-top:20px;color:#425962}footer p{max-width:1000px}#empty{padding:20px;text-align:center}
@media(max-width:1040px){.cardset{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:720px){.cardset{grid-template-columns:1fr}.numbers{grid-template-columns:1fr 1fr}main{padding:0 14px 18px}article{padding:14px}.mast{padding:20px 0}input{width:100%}nav{gap:6px}button{padding:6px 9px;font-size:14px}svg{height:230px}}
@media print{nav{display:none}article{break-inside:avoid}.cardset{display:block}body{background:white}article{margin-bottom:20px}}
"""

SCRIPT="""
const query=document.querySelector('input'),cards=Array.from(document.querySelectorAll('article')),options=Array.from(document.querySelectorAll('button'));
function update(){
 const active=document.querySelector('.on').value,needle=query.value.trim().toLowerCase();
 let n=0;
 for(const c of cards){
   const kind=active==='all'||active===c.dataset.kind||(active==='limit'&&c.dataset.alert==='1')||(active==='fail'&&c.dataset.pass==='0');
   c.hidden=!(kind&&(c.id+' '+c.querySelector('h2').innerText+' '+c.querySelector('header').innerText+' '+c.querySelector('p').innerText).toLowerCase().includes(needle));
   n+=Number(!c.hidden);
 }
 document.querySelector('#count').innerText='显示 '+n+' / '+cards.length+' 图';
 document.querySelector('#empty').hidden=Boolean(n);
}
options.forEach(b=>b.onclick=()=>{options.forEach(t=>t.classList.toggle('on',t===b));update()});
document.querySelector('select').onchange=e=>document.body.dataset.model=e.target.value;
query.oninput=update;
const choice=options.find(t=>t.value===location.hash.slice(1)); if(choice)choice.click();else update();
"""


def atlas(root):
    rooms=read(root/'地图.json');report=read(root/'摘要.json');paths=read(root/'图形轨迹.json')
    records={(r['id'],r['model']):r for r in rows(root/'逐圈.csv')}
    demands={(r['id'],r['model']):r for r in rows(root/'起步复用与轮端需求.csv')}
    stations=rows(root/'三点与返程.csv')
    a=report['合计']
    trips=sum(int(q['excess_steps'])>0 for q in demands.values())
    out=[f'''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P30W · 双模型巡检图鉴</title><style>{CSS}</style><body>
<div class="mast"><main><div class="stamp">P30W-C0-HW0D3　/　MUJOCO　/　平地仿真</div>
<h1>双模型巡检图鉴</h1>
<p>沿实际仿真轨迹核验三处巡点和返程。蓝色与棕色分别代表两套动力学模型，轮端力矩需求超限单独标注。</p>
<div class="numbers">
<div>去旋转和镜像后<strong>{report['unique']} 张布局</strong></div>
<div>路线通过<strong>{a['passed']} / {a['expected']} 圈</strong></div>
<div>最小静态净距<strong>{a['gap_mm']:.1f} mm</strong></div>
<div>轮端需求超过 60 N·m<strong>{trips} 圈</strong></div>
</div></main></div><main><nav>
<input type="search" placeholder="输入图号或场景名称" aria-label="查找布局">
<button value="all" class="on">全部</button><button value="new">新增</button><button value="old">原有</button>
<button value="limit">需求超限</button><button value="fail">路线失败</button>
<select aria-label="显示轨迹"><option value="both">叠加两版轨迹</option><option value="sr9">只看 SR9</option><option value="fit1">只看 FIT1</option></select>
<span id="count" aria-live="polite"></span></nav>
<div class="legend"><b class="sr9">━━ SR9</b>　<b class="fit1">┄┄ FIT1</b>　<i>○ 两版最窄处</i>　灰色为障碍物，网格边长 1 米。由“返”起步，按 1、2、3 巡检后回到起点。</div>
<div id="empty" hidden>没有符合当前筛选条件的布局。</div><div class="cardset">''']
    for k in sorted(rooms,key=lambda x:(x<'P65',x)):
        out.append(card(k,rooms[k],records,demands,paths,[r for r in stations if r['id']==k]))
    out.append(f'''</div><footer><p>图中采用 20 毫秒基座真值轨迹，绘图按路程抽稀。净距由完整采样间的折线到墙和箱体的最近距离扣除 586 毫米外接圆半径。红环固定表示两版中更窄处。</p>
    <p>取证和签收分别核对位置、朝向和停稳窗口。轮端需求取限幅前的模型数据。场景标签与物体名称仅表示设计用途，未验证真机、自然图像识别或三维碰撞。</p>
    </footer></main><script>{SCRIPT}</script></body></html>''')
    return '\n'.join(out)


if __name__=='__main__':
    root=HERE/sys.argv[1]
    need(root.resolve().is_relative_to(HERE),'local output')
    with (root/'双模型巡检图鉴.html').open('x') as f:f.write(atlas(root))
