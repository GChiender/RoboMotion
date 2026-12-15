"""Build a self-contained D12 phase review from the sealed board-time metrics only."""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

PINS={
    '汇总':'73ddc275aea2b512887638939b296425708ab512c295cac624ae17b9afe361b1',
    '频率':'851dff42f2de31e770ec619851bb5b15b03190c9748647679ebc2c240845ae84',
    '分解':'e5256c7a0607ba1bf336ea95a532e02a1bbc4598bac2b6d80d3105cb456f7a44'
}

def render(path):
    data={k:{e:[{} for i in range(27)] for e in ('all','D1L','D1R','D2L','D2R')}
          for k in ('wheel','leg','gyro')}
    for name,h in PINS.items():
        raw=(Path(path)/(name+'.csv')).read_bytes()
        if sha256(raw).hexdigest()!=h:raise ValueError('source mismatch '+name)
        for row in csv.DictReader(StringIO(raw.decode('utf-8-sig'))):
            if row['series']!='D12':continue
            d=data[row['kind']][row['event']][int(row['trial'])]
            if name=='汇总':
                mse=float(row['mse'])
                values=[float(row[k]) for k in ('stride_phase','stride_amp','bias_sq')]
                d.update(mse=mse,rmse=float(row['rmse']),parts=[*values,mse-sum(values)],
                         n=int(row['frames']),axes=[])
            elif name=='频率':
                d.update(usable=row['identified']=='1',real=float(row['real_hz']),hz=float(row['sim_hz']),
                         drift=float(row['drift_hz']) if row['drift_hz'] else None)
            elif name=='分解':
                d['axes'].append(float(row['rmse']))
    return PAGE.replace('@@DATA@@',json.dumps(data,allow_nan=False,separators=(',',':')))

PAGE=r'''<!doctype html>
<html lang="zh-CN" data-type="software">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="page-type" content="software"><meta name="site-kind" content="software">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>P30W · 步频与相位</title>
<style>
*{box-sizing:border-box}
:root{--paper:#f4f6f5;--ink:#172f36;--faint:#536b71;--line:#d6e1df;--blue:#006d68;--rust:#a34a29;--sea:#1c817a;--pale:#e4f4f0}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 "Noto Sans CJK SC","Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1230px;margin:auto;padding:0 38px 26px}
header,.head,.controls,.tabs,.section-title,.key,.stack-label,.score,.legend,.chart-title{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{min-height:63px;border-bottom:1px solid var(--line);font-weight:600;font-size:13px;color:var(--faint)}
header strong{color:var(--ink);font:700 16px/1.5 system-ui,sans-serif;letter-spacing:.04em;display:inline-flex;gap:11px;align-items:center}
.mark{width:27px;height:19px;background:linear-gradient(90deg,var(--blue) 0 14%,transparent 14% 28%,var(--blue) 28% 43%,transparent 43% 57%,var(--blue) 57% 72%,transparent 72% 86%,var(--blue) 86%);transform:skew(-19deg)}
span,button,summary,select{font-variant-numeric:tabular-nums}
.head{padding:25px 0 22px;flex-wrap:wrap}
h1,h2,p{margin:0}
h1{font-size:clamp(29px,3.2vw,40px);letter-spacing:-.03em;line-height:1.28;font-weight:700}
h2{font-size:18px;letter-spacing:-.015em}
p,small,.units,.sub{color:var(--faint);font-size:13px}
.head p{margin-top:6px;font-size:14px}
.controls{flex-wrap:wrap}
button,select{background:none;color:inherit;font-weight:600;font-size:14px;line-height:1.3;font-family:inherit;cursor:pointer;border:0;border-radius:6px;min-height:40px;padding:0 15px;transition:background .15s,transform .15s}
button:focus-visible,summary:focus-visible,select:focus-visible{outline:3px solid #9b6915;outline-offset:2px}
button:active{transform:translateY(1px)}
button:hover{background:#e5eeeb}
button[aria-pressed=true]{background:var(--ink);color:#fff}
.tabs{border:1px solid var(--line);gap:1px;background:white;border-radius:9px;padding:3px}
.controls label{display:flex;gap:6px;align-items:center;color:var(--faint);font-size:13px}
select{font-size:14px;background:#fff;border:1px solid var(--line);color:var(--ink);min-height:46px;padding:0 10px}
main>nav{display:flex;border-bottom:1px solid var(--line);gap:4px;margin-bottom:20px;flex-wrap:wrap}
nav button{display:flex;align-items:center;gap:8px;min-height:46px;border-radius:0;padding:0 16px;color:var(--faint);font-size:14px}
nav button[aria-pressed=true]{color:var(--blue);background:transparent;box-shadow:inset 0 -3px var(--blue);font-weight:700}
.board{display:grid;grid-template-columns:1.16fr 1fr;background:white;border:1px solid var(--line);border-radius:14px;overflow:hidden}
article,aside{min-width:0;padding:25px 28px}
aside{border-left:1px solid var(--line);background:#fcfdfd}
.score{justify-content:start;gap:23px;margin:24px 0 22px}
#value{font-size:clamp(38px,5vw,68px);font-weight:600;color:var(--rust);letter-spacing:-.065em;line-height:1.03;white-space:nowrap}
#value.small{font-size:clamp(25px,3.7vw,43px)}
#value.good{color:var(--blue)}
#framing{font-size:15px;line-height:1.6;max-width:225px;font-weight:600}
.line{display:grid;grid-template-columns:1.1fr .8fr 1fr 1fr;gap:9px;align-items:baseline}
figcaption,.line{font-size:13px;color:var(--faint)}
.line b{color:var(--ink);font-weight:600}
.line>*:not(:first-child){text-align:right}
.line>span:last-child{font-weight:600}
.line span{font-variant-numeric:tabular-nums}
figcaption{margin-bottom:6px}
.stack{border-radius:5px;height:14px;background:#ecf0ee;display:flex;overflow:hidden}
.stack i,.change i{display:block;transition:width .35s ease}
.stack i:nth-child(1){background:var(--sea)}
.stack i:nth-child(2){background:#99d3c6}
.stack i:nth-child(3){background:#ca8462}
.stack i:nth-child(4){background:#98a7b1}
.legend{justify-content:start;gap:7px 17px;font-size:12px;margin:11px 0 17px;flex-wrap:wrap;color:var(--faint)}
.legend span:before,.part:before{display:inline-block;content:"";height:9px;width:9px;background:var(--paint);border-radius:2px;margin-right:6px}
.stack-label{font-size:13px;margin:10px 0 5px}
.stack-label b{font-weight:600}
#ledger .line{padding:8px 0;border-top:1px solid #e6eeec}
#ledger .line:first-child{font-size:12px}
#ledger .line:last-child{font-weight:700;color:var(--ink);border-top:1px solid #99acab}
.pos{color:var(--rust)}.neg{color:var(--blue)}
.units{white-space:nowrap}
.hint{font-size:13px;line-height:1.7;color:var(--faint);margin:10px 0 18px}
.chart-title{margin-top:16px;padding:0 10px;display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;text-align:right;font-size:12px;color:var(--faint);gap:3px;white-space:nowrap}.chart-title span:first-child{text-align:left}#calc{font-size:12px;margin-top:5px;font-family:system-ui,sans-serif;white-space:nowrap}
.dot{display:inline-block;width:9px;height:9px;border-radius:100%;background:var(--ink);margin-right:6px}
.d1{background:white;outline:2px solid var(--rust);outline-offset:-1px}
.d2{background:var(--blue);border-radius:1px;transform:rotate(45deg)}
.choose{width:100%;text-align:left;padding:11px 10px;border-bottom:1px solid #dfe9e6;display:block;border-radius:3px;margin:0;height:auto}
.choose[aria-pressed=true]{background:var(--pale);color:var(--ink);box-shadow:inset 3px 0 var(--blue)}
.choose strong{font-size:13px}
.choose-top{display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;gap:3px}
.choose-top>span{text-align:right;font-size:13px;white-space:nowrap}
.spectrum{position:relative;height:14px;margin:9px 7px 0}
.spectrum:before{content:"";position:absolute;left:0;right:0;top:6px;border-bottom:1px solid #bccbc8}
.spectrum .dot{position:absolute;margin:0;top:2px;margin-left:-4.5px}
.spectrum .d1{top:0px}
.spectrum .d2{top:5px}
.scale{display:flex;justify-content:space-between;color:var(--faint);font-size:12px;padding:0 12px}
#cadence{padding:14px 0 9px;font-size:14px;line-height:1.75}
#cadence p{margin-top:6px}
.unitline{color:var(--faint);font-size:12px}
footer{padding-top:19px;color:var(--faint);font-size:13px}
#detail{margin-top:16px;padding:0 22px;background:#fff;border:1px solid var(--line);border-radius:10px}
summary{cursor:pointer;font-weight:600;padding:15px 0}
table{width:100%;font-size:14px;text-align:right;border-collapse:collapse;margin-bottom:18px}
td,th{padding:7px 0;border-top:1px solid var(--line)}
td:first-child,th:first-child{text-align:left}
.strap{font-family:system-ui,sans-serif;letter-spacing:.035em}
@media(max-width:1050px){main{padding:0 22px 24px}article,aside{padding:21px 18px}.score{gap:15px}}
@media(max-width:890px){.board{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid var(--line)}.head{gap:16px}.head>div:first-child{width:100%}.controls{width:100%}nav button{padding:0 8px;font-size:13px}.score{margin:18px 0}#value{font-size:56px}#framing{max-width:unset}#cadence{padding-bottom:0}}
@media(max-width:560px){main{padding:0 12px 18px}header{min-height:50px;font-size:12px}header strong{font-size:14px}.strap{display:none}.head{padding:20px 0 12px;gap:12px}.head p{font-size:13px}.controls{gap:7px}.controls button{padding:0 10px;font-size:14px}.controls label{gap:3px}nav button{flex:1;line-height:1.35;padding:4px 1px 8px;gap:3px;font-size:12px;flex-direction:column;justify-content:center}nav button span{display:block;font-size:11px}main>nav{margin:0 0 13px}article,aside{padding:17px 14px}h2{font-size:16px}.score{gap:13px}#value{font-size:48px}#framing{font-size:13px}.line{gap:4px;font-size:12px}.line>*{white-space:nowrap}.legend{gap:7px 12px;font-size:11px}.part:before{margin-right:3px}.choose{padding:11px 6px}.units{font-size:12px}#detail{padding:0 14px}table{font-size:12px}.unitline,footer{font-size:12px}}
@media(max-width:380px){.controls button{padding:0 8px}.controls label{font-size:12px}select{padding:0 6px}.score{flex-wrap:wrap;gap:7px}.line{font-size:11px;gap:3px}.part:before{display:none}.choose-top>span,.choose strong{font-size:12px}.chart-title{font-size:11px;padding:0 6px}.dot{margin-right:3px}#value{font-size:41px}.head p{font-size:12px}.section-title{gap:5px}main>nav{gap:1px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
<main>
<header><strong><i class="mark"></i>P30W <span class="strap">/ C0-HW0D3</span></strong><span>历史实录对照　·　离线仿真</span></header>
<div class="head">
<div><h1>步频与相位</h1><p>D12 连续四转　·　原始板端时钟　·　50 Hz 采样</p></div>
<div class="controls"><div class="tabs" role="group" aria-label="信号"><button data-kind="wheel">轮速</button><button data-kind="leg">腿位</button><button data-kind="gyro">陀螺</button></div><label>候选参数<select id="trial" aria-label="候选参数"></select></label></div>
</div>
<nav aria-label="观察窗口"><button data-event="all">全程<span>52.2 s</span></button><button data-event="D1L">D1 左转<span>核心段</span></button><button data-event="D1R">D1 右转<span>核心段</span></button><button data-event="D2L">D2 左转<span>核心段</span></button><button data-event="D2R">D2 右转<span>核心段</span></button></nav>
<section class="board" aria-label="分解对照">
<article data-enter>
<div class="section-title"><h2 id="title"></h2><span id="frames" class="units"></span></div>
<div class="score" aria-live="polite"><span id="value"></span><div><div id="framing"></div><p id="calc"></p></div></div>
<div id="stacks"></div>
<div class="legend" id="legend"></div>
<div id="ledger"></div>
<div class="unitline" id="basis"></div>
</article>
<aside>
<div class="section-title"><h2 id="right"></h2><span class="units">主峰频率 · Hz</span></div>
<p class="hint">每次转向去掉指令开头和末尾各 1.5 秒。选择一行查看该核心段的误差。</p>
<div class="chart-title"><span>核心段</span><span><i class="dot"></i>实机</span><span><i class="dot d2"></i>原仿真 00</span><span><i class="dot d1"></i>候选 <b id="chosen"></b></span></div>
<div id="peaks"></div>
<div class="scale"><span id="lo"></span><span id="hi"></span></div>
<div id="cadence"></div>
</aside>
</section>
<details id="detail"><summary id="label"></summary>
<table><thead><tr><th>轴</th><th>原仿真</th><th>候选</th><th>变化</th></tr></thead><tbody id="rows"></tbody></table>
</details>
<footer>主峰取自加窗后的频谱，显示小数位仅便于复算。相位与包络只统计 1.5–2.75 Hz，均值项为偏差平方，其他频率合并显示。各项有增有减，单项可超过净变化。以第 15 号作为默认对照，未替换原模型。相位偏差不能直接换算成电机时延，结果仍需跨场实测。</footer>
</main>
<script id="data" type="application/json">@@DATA@@</script>
<script>
'use strict';
const by=id=>document.getElementById(id),data=JSON.parse(by('data').textContent);
const titles={wheel:'轮速',leg:'腿位',gyro:'陀螺'},windows={D1L:'D1 左转',D1R:'D1 右转',D2L:'D2 左转',D2R:'D2 右转'};
const colors=['#1c817a','#99d3c6','#ca8462','#98a7b1'],parts=['相位差','包络差','均值差','其他频率'];
const fixed=(n,d=3)=>n.toFixed(d).replace('-','−'),signed=(x,d=4)=>(x>=0?'+':'')+fixed(x,d);
const tint=x=>x>0?'pos':'neg',tag=i=>String(i).padStart(2,'0');
const val=(n,d)=>Math.abs(n)<Math.pow(10,-d)&&n!==0?n.toExponential(1).replace('-','−'):fixed(n,d);
let kind='wheel',ev='all',trial=15;
for(let i=1;i<=26;i++)by('trial').add(new Option(tag(i),i,false,i===15));
const names=['左前','右前','左后','右后'];
by('legend').innerHTML=parts.map((l,i)=>'<span style="--paint:'+colors[i]+'">'+l+'</span>').join('');
for(const [e,name] of Object.entries(windows)){
 const btn=document.createElement('button');
 btn.className='choose';btn.dataset.event=e;by('peaks').appendChild(btn);
}
function draw(){
 const unit=kind==='leg'?'rad':'rad/s',ms=kind==='leg'?'rad²':'(rad/s)²';
 const all=data[kind],b=all[ev][0],c=all[ev][trial],diff=c.mse-b.mse,phase=c.parts[0]-b.parts[0];
 const ratio=diff>0&&phase>0&&phase/diff<=1.5&&kind!=='gyro';
 const digits=kind==='wheel'?4:kind==='leg'?6:5;
 const dx=(x,n)=>'<span class="'+tint(x)+'">'+(x>=0?'+':'')+val(x,n)+'</span>';
 document.querySelectorAll('button').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.kind===kind||el.dataset.event===ev)));
 by('title').textContent=titles[kind]+'误差分解';
 by('frames').textContent=(ev==='all'?'全程':windows[ev])+' · '+c.n+' 帧';
 by('value').textContent=ratio?fixed(100*phase/diff,1)+'%':signed(c.rmse-b.rmse,5);
 by('value').className=ratio?'':diff>0?'small':'small good';
 by('calc').textContent=ratio?fixed(phase,digits+1)+' ÷ '+fixed(diff,digits+1):'';
 by('framing').textContent=ratio?'新增均方误差来自 1.5–2.75 Hz 相位差':'候选相对原仿真的 RMSE 变化，单位 '+unit;
 const max=Math.max(b.mse,c.mse);
 by('stacks').innerHTML=[b,c].map((r,i)=>'<div class="stack-label"><b>'+(i?'候选 '+tag(trial):'原仿真 00')+'</b><span>RMSE　'+fixed(r.rmse,5)+' '+unit+'</span></div><div class="stack">'+r.parts.map(x=>'<i style="width:'+100*x/max+'%"></i>').join('')+'</div>').join('');
 by('ledger').innerHTML='<div class="line"><span>分项</span><span>原仿真</span><span>候选</span><span>变化</span></div>'+[...parts,'合计'].map((name,i)=>{
  const x=i===4?b.mse:b.parts[i],y=i===4?c.mse:c.parts[i];
  return '<div class="line"><span>'+name+'</span><span>'+val(x,digits)+'</span><span>'+val(y,digits)+'</span>'+dx(y-x,digits)+'</div>'
 }).join('');
 by('basis').textContent='条形与分项按均方误差（MSE）计算，单位 '+ms+'。';
 by('right').textContent='四段'+titles[kind]+'对照';
 by('chosen').textContent=tag(trial);
 const triples=Object.keys(windows).map(e=>[all[e][0].real,all[e][0].hz,all[e][trial].hz]);
 const flat=triples.flat(),lo=Math.floor((Math.min(...flat)-.008)*100)/100,hi=Math.ceil((Math.max(...flat)+.008)*100)/100;
 by('lo').textContent=fixed(lo,2);by('hi').textContent=fixed(hi,2);
 by('peaks').querySelectorAll('button').forEach((btn,i)=>{
  const e=btn.dataset.event,a=triples[i];
  btn.innerHTML='<div class="choose-top"><strong>'+windows[e]+'</strong>'+a.map(v=>'<span>'+fixed(v)+'</span>').join('')+'</div><div class="spectrum">'+a.map((v,j)=>'<i class="dot d'+[0,2,1][j]+'" style="left:'+100*(v-lo)/(hi-lo)+'%"></i>').join('')+'</div>';
 });
 const hz=x=>signed(x,3)+' Hz';
 if(kind==='gyro'){
  by('cadence').innerHTML='<strong>主峰频带不一致</strong><p>三轴实测主峰在 6 Hz 以上。仿真与实测主峰不同带，不能直接比较步频漂移。</p>'
 }else if(ev==='all'){
  const delta=triples.map(v=>v[2]-v[0]);
  by('cadence').innerHTML='<strong>候选与实机的频差</strong><p>两次左转为 '+hz(delta[0])+' 和 '+hz(delta[2])+'。两次右转为 '+hz(delta[1])+' 和 '+hz(delta[3])+'。</p>';
 }else{
  by('cadence').innerHTML='<strong>'+windows[ev]+'　候选频差 '+hz(c.hz-c.real)+'</strong><p>每秒相位变化从 '+signed(b.drift,3)+' 周变为 '+signed(c.drift,3)+' 周。正值代表仿真逐渐领先。</p>';
 }
 by('label').textContent='逐轴 RMSE　·　'+c.axes.length+' 轴　'+unit;
 by('rows').innerHTML=c.axes.map((x,i)=>{
  const title=kind==='leg'?names[i%4]+['髋','大腿','小腿'][Math.floor(i/4)]:kind==='wheel'?names[i]+'轮':'陀螺 '+['X','Y','Z'][i];
  return '<tr><td>'+title+'</td><td>'+fixed(b.axes[i],5)+'</td><td>'+fixed(x,5)+'</td><td class="'+tint(x-b.axes[i])+'">'+signed(x-b.axes[i],5)+'</td></tr>';
 }).join('');
}
for(const button of document.querySelectorAll('button'))button.addEventListener('click',()=>{
 if(button.dataset.kind)kind=button.dataset.kind;
 if(button.dataset.event)ev=button.dataset.event;
 draw();
});
by('trial').addEventListener('change',e=>{trial=Number(e.target.value);draw()});
draw();
</script>
</html>
'''
