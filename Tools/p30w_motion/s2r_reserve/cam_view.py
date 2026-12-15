"""Standalone HTML for the measured inter-frame increments. Standard library only."""
import csv
import json
from pathlib import Path
import sys


def _load(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def payload(root: Path) -> dict:
    def tag(r):
        return r['event'] + '/' + r['camera']

    motion={(tag(r),int(r['seq'])):r for r in _load(root/'姿态增量.csv')}
    phases={(tag(r),r['region']):r for r in _load(root/'时移检验.csv')}
    result={}
    for part in ('开发','复验'):
        for f in _load(root/part/'帧间.csv'):
            k=tag(f)
            entry=result.setdefault(k,dict(rows=[],shifts=[]))
            seq=int(f['seq'])
            r=motion.pop((k,seq),None)
            values=[None]*10
            if r:
                keys=['original']+[s+'_'+a for a in 'xyz' for s in ('gyro','quat','opt')]
                values=[round(float(r[key]),8) for key in keys]
            entry['rows'].append([seq,int(f['selected']),*values])
    if motion:
        raise ValueError('unmatched motion')
    for k,entry in result.items():
        for region in ('all','inner','outer','upper','lower'):
            r=phases[k,region]
            entry['shifts'].append([int(r[x]) for x in ('best_ms','lo_ms','hi_ms','n')]
                                   +[float(r[x]) for x in ('zero','locked','late70')])
    return result


def render(root: Path) -> str:
    data=json.dumps(payload(root),allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    return PAGE.replace('__DATA__',data)


PAGE="""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline'">
<title>P30W 双摄与惯导 · 转动对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1100px;background:#f3f6f7;color:#192f43;padding:20px;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,p{margin:6px 0 12px}header{letter-spacing:1.6px;color:#086659;font-weight:700}h1,h2{margin:0;line-height:1.35}h1{font-size:clamp(22px,4vw,30px)}h2{font-size:18px}section{background:white;border:1px solid #d9e0e4;padding:18px;border-radius:12px;margin:14px 0}
label{display:flex;gap:8px;align-items:center}select{border:1px solid #b8c7cb;border-radius:6px;color:#132f41;background:white;padding:7px;font:inherit}
nav,.legend{display:flex;flex-wrap:wrap;gap:10px 18px}nav{margin:16px 0}.legend{font-size:14px;align-items:center}.legend b:before{content:'━ ';font-weight:bold}svg{width:100%;display:block}input{width:100%;accent-color:#087664}
#rating{font-size:18px;font-weight:600;color:#075c50}#cursor{background:#eff5f6;padding:10px;border-radius:6px}figure{margin:8px 0}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;white-space:nowrap}td,th{padding:6px;border-bottom:1px solid #edf0f4}th{background:#ebf1f3}th:first-child,td:first-child{text-align:left}small{color:#455d6b;font-size:14px}
@media(max-width:630px){body{padding:10px}section{padding:10px}nav{gap:8px}select{padding:5px}td,th{padding:5px;font-size:13px}}
</style>
<header>P30W · C0-HW0D3　/　离线历史复验</header>
<h1>双摄与惯导的转动对照</h1>
<p>以相邻影像间的机身角增量核对转向。每个点约 0.1 秒，单位为度。保留原始帧号和标时，IMU 两端统一取标时加 11 毫秒。</p>
<nav>
<label>段落<select id="ev"><option>D1</option><option>D2</option><option>D0</option><option>C1</option><option>C2</option><option>C3</option><option>C4</option><option>C5</option><option>C6</option><option>C7</option></select></label>
<label>镜头<select id="cam"><option value="video0">后视 · video0</option><option value="video2">前视 · video2</option></select></label>
<label>机身轴<select id="axis"><option value="2">Z 向上</option><option value="0">X 向前</option><option value="1">Y 向左</option></select></label>
</nav>
<section>
<h2 id="title"></h2>
<p id="rating"></p>
<div class="legend"><b style="color:#132d56">陀螺积分</b><b style="color:#7655a8">姿态四元数</b><b style="color:#00806c">刚性模型</b><b style="color:#bd581c" id="old">原水平估算</b></div>
<figure><svg id="motion" role="img" aria-label="机身角增量与视觉估计"></svg></figure>
<h2>视觉减陀螺积分</h2>
<figure><svg id="error" role="img" aria-label="残差随帧号变化"></svg></figure>
<label>逐帧检查<input type="range" id="pos" min="0" step="1" value="0"></label>
<div id="cursor" aria-live="polite"></div>
<small>点击图形或移动滑块。无有效跟踪的间隔留空。四元数与陀螺出自同一 IMU，误差存在相关性。原水平估算只给出 Z 轴。</small>
</section>
<section>
<h2>相位辨识 · 固定用 Z 轴</h2>
<p>扫描原标时前后 150 毫秒。表内时移单位为毫秒，三组误差均为角增量 RMSE（度）。近优范围取最低 RMSE 上浮 5% 以内的最早和最晚采样点，不能作为置信区间。</p>
<div style="overflow:auto"><table><thead><tr><th>区域</th><th>有效数</th><th>最低点</th><th>近优范围</th><th>0 ms</th><th>+11 ms</th><th>+70 ms</th></tr></thead><tbody id="grid"></tbody></table></div>
<p>两路相位须分别查看。纹理、平移视差、斜装与滚动快门会混入估计，按行差异不足以反推出读出时间。相位只反映画面运动与已记录惯导的相对位置，不能解释成曝光到控制端的图龄。</p>
<small>D1 用于拟合。D2 与 D0 是同场其他片段，C1 至 C7 是另一场历史复验。各段都曾在先前分析中使用，尚无新场盲测。</small>
</section>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id), fmt=v=>v.toFixed(3)+'°';
let rows=[], idx=0, geo=[];
function graph(id,series,height){
 const svg=$(id),w=Math.max(290,Math.round(svg.clientWidth)), a=50,b=w-14,t=12,h=height-38;
 const x=i=>a+(b-a)*i/(rows.length-1), get=(r,f)=>r[2]===null?null:f(r);
 const z=Math.max(.01,...rows.flatMap(r=>series.map(([f])=>Math.abs(get(r,f)))))*1.06;
 const y=v=>t+(1-v/z)*h/2;
 let out='';
 for(let q of [-1,-.5,0,.5,1]){
  const v=q*z;
  out+='<path d="M'+a+' '+y(v)+'H'+b+'" stroke="'+(q?'#dfe7ea':'#91a6b2')+'"/><text x="'+(a-6)+'" y="'+(y(v)+4)+'" text-anchor="end" font-size="11" fill="#41566b">'+v.toFixed(2)+'</text>';
 }
 for(let j=0;j<=4;j++){
  const i=Math.round((rows.length-1)*j/4);
  out+='<text x="'+x(i)+'" y="'+(height-5)+'" text-anchor="middle" font-size="11" fill="#41566b">'+rows[i][0]+'</text>';
 }
 for(let [f,color] of series){
  let path='',start=true;
  rows.forEach((r,i)=>{let v=get(r,f);if(v===null){start=true;return}
   path+=(start?'M':'L')+x(i).toFixed(2)+' '+y(v).toFixed(2);start=false});
  out+='<path d="'+path+'" fill="none" stroke="'+color+'" stroke-width="1.6" stroke-linejoin="round"/>';
 }
 out+='<line id="'+id+'marker" y1="'+t+'" y2="'+(t+h)+'" stroke="#495463" stroke-dasharray="3 3"/>';
 svg.setAttribute('viewBox','0 0 '+w+' '+height);svg.innerHTML=out;
 svg.onclick=e=>{$('pos').value=Math.round((e.offsetX-a)/(b-a)*(rows.length-1));inspect()};
 geo.push([id,x]);
}
function inspect(){
 let n=+$('pos').value,r=rows[n];
 for(let [id,x] of geo){let mark=$(id+'marker');for(let k of ['x1','x2'])mark.setAttribute(k,x(n))}
 $('cursor').textContent='结束帧 '+r[0]+' · '+r[1]+' 个点　'+(r[2]===null?'缺测，未插值':
 '陀螺 '+fmt(r[idx])+'　姿态 '+fmt(r[idx+1])+'　视觉 '+fmt(r[idx+2])+'　误差 '+fmt(r[idx+2]-r[idx])+(idx===9?'　原版 '+fmt(r[2]):''));
}
function draw(reset){
 const ev=$('ev').value, cam=$('cam').value, cur=data[ev+'/'+cam];
 rows=cur.rows; idx=3+3*Number($('axis').value);geo=[];
 const ok=rows.filter(r=>r[2]!==null), err=i=>Math.sqrt(ok.reduce((s,r)=>s+(r[i]-r[idx])**2,0)/ok.length);
 $('title').textContent=ev+' · '+cam+'　'+(ev==='D1'?'开发拟合':ev[0]==='C'?'跨场历史复验':'同场历史复验')+'　有效 '+ok.length+' / '+rows.length;
 $('rating').textContent='RMSE　'+(idx===9?'原版 '+fmt(err(2))+' → ':'')+'刚性模型 '+fmt(err(idx+2));
 $('pos').max=rows.length-1;if(reset)$('pos').value=0;
 let angles=[[r=>r[idx],'#132d56'],[r=>r[idx+1],'#7655a8']], errors=[];
 $('old').hidden=idx!==9;
 if(idx===9){angles.push([r=>r[2],'#bd581c']);errors.push([r=>r[2]-r[idx],'#bd581c'])}
 angles.push([r=>r[idx+2],'#00806c']);errors.push([r=>r[idx+2]-r[idx],'#00806c']);
 graph('motion',angles,235);graph('error',errors,160);
 $('grid').innerHTML=cur.shifts.map(([s,l,h,n,a,b,c],i)=>'<tr>'+[['全幅','内圈 ≤180 px','外圈 >180 px','上半','下半'][i],n,s,l+' ~ '+h,...[a,b,c].map(x=>x.toFixed(3))].map(z=>'<td>'+z+'</td>').join('')+'</tr>').join('');
 inspect()
}
for(let id of ['ev','cam','axis'])$(id).onchange=()=>draw(id!=='axis');
$('pos').oninput=inspect;window.onresize=()=>draw(false);draw(true);
</script>
</html>
"""


if __name__ == '__main__':
    root=Path(sys.argv[1])
    with (root.parent/'姿态对照.html').open('x',encoding='utf-8') as target:
        target.write(render(root))
