"""Deterministic offline four-event browser, stdlib only. No pickle or network."""
import ast,csv,hashlib,json,math,struct,sys
from pathlib import Path
from zipfile import ZipFile

def array(archive,name,shape):
    """Read only the fixed C-order numeric arrays used by rr_roll/rr_report."""
    with archive.open(name+'.npy')as stream:
        if stream.read(8)!=b'\x93NUMPY\x01\x00':raise ValueError(name)
        n=int.from_bytes(stream.read(2),'little')
        if n>1024:raise ValueError(name)
        info=ast.literal_eval(stream.read(n).decode('ascii'))
        integer=name.endswith('_ns')
        if info!=dict(descr='<i8' if integer else '<f8',fortran_order=False,shape=shape):
            raise ValueError(name)
        count=math.prod(shape)
        return struct.unpack('<'+str(count)+('q'if integer else'd'),stream.read(8*count+1))

def render(root:Path)->str:
    files=json.loads((root/'结果.json').read_text())['files']
    def checked(file):
        path=root/file
        if hashlib.sha256(path.read_bytes()).hexdigest()!=files[file]:raise ValueError(file)
        return path
    def rows(table):
        with checked(table+'.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    axes=rows('逐轴')
    contacts=rows('轮地')
    out={}
    for k in ['D2L','D2R','CL3','CR2']:
        with ZipFile(checked('review/'+k+'_real.npz'))as f:
            t=[v/1.e6 for v in array(f,'state_ns',(100,))]
            ti=[v/1.e6 for v in array(f,'imu_ns',(40,))]
            x=array(f,'state',(100,16,8))
            imu=array(f,'imu',(40,10))
        models=('base','m57')
        with ZipFile(checked('review/'+k+'.npz'))as f:
            dense=[array(f,m+'_dense',(401,42))for m in models]
            load=[array(f,m+'_contact',(400,4,5))for m in models]
        def select(table,mode):
            return [v for v in table if v['case']==k and v['mode']==mode and v['band']=='all']
        a,b=[select(axes,m)for m in models]
        rows19=[];signals=[]
        for i,(u,v) in enumerate(zip(a,b,strict=True)):
            if i<16:
                y=x[8*i+int(i>=12)::128]
                col=i+(10 if i<12 else 26)
                time=t
            else:y=imu[i-13::10];col=i-9;time=ti
            values=[y]
            for series,row in zip(dense,[u,v]):
                pred=[]
                for stamp in time:
                    j=int(stamp*2)
                    q=42*j+col
                    pred.append(series[q]+(series[q+42]-series[q])*(stamp*2-j))
                rms=math.sqrt(sum((v1-v2)**2 for v1,v2 in zip(pred,y))/len(y))
                if abs(rms-float(row['rmse']))>1.e-9:raise ValueError('series mismatch')
                values.append(pred)
            rows19.append([u['axis'],float(u['rmse']),float(v['rmse']),int(u['passed']),int(v['passed'])])
            signals.append(values)
        out[k]=dict(t=t,ti=ti,s=signals,rows=rows19,N=[[z[5*i+1::20]for z in load]for i in (2,3)],
            calf=[x[8*i+2::128]for i in (10,11)],
            contact=[[[float(u[tag]) if u[tag]else None for tag in
                ('load_ms','calf_pair_ms','longitudinal_mps','lateral_mps','peak_N')]
                for u in select(contacts,m)[-2:]]for m in models])
    return PAGE.replace('@@DATA@@',json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P30W · 制动与轮地接触</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1230px;color:#142e3a;background:#f5f5f0;font:15px/1.6 system-ui,sans-serif;padding:3vw;font-variant-numeric:tabular-nums}h1,h2,p{margin:0 0 .6rem}h1{font-size:clamp(23px,4vw,39px);letter-spacing:-.03em}h2{font-size:19px}header{border-top:4px solid #153e48;padding-top:15px}strong{color:#08675a}small,footer{color:#496271}nav{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin:18px 0}button{border:1px solid #abbfc0;border-radius:6px;padding:8px 14px;background:white;color:inherit;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#133f49;color:white;border-color:#133f49}button:focus-visible{outline:3px solid #a93c25}main{display:grid;grid-template-columns:minmax(0,1.53fr) minmax(405px,1fr);gap:18px}section,aside{background:white;padding:18px;border:1px solid #d3dfdd;border-radius:10px}table{width:100%;border-collapse:collapse;text-align:right;font-size:13px}td,th{padding:5px 3px;border-bottom:1px solid #e1e9e5;white-space:nowrap}td:first-child,th:first-child{text-align:left}tr.sel{background:#e4f4f1}td button{padding:2px 4px;color:#124b57;border:0;background:none}td button:hover{text-decoration:underline}.warn{color:#a03e23}.pass{color:#076353}.line{display:flex;justify-content:space-between;gap:9px;flex-wrap:wrap}.chart{display:block;width:100%;height:auto}.bar{display:flex;gap:10px;align-items:center;margin:8px 0}.bar input{flex:1;min-width:60px;accent-color:#0b6b62}#read{min-height:48px;font-size:14px}.amber{color:#b05c17}.teal{color:#00796c}footer{padding:18px 0}.scroller{overflow-x:auto}hr{border:0;border-top:1px solid #d8e1db;margin:16px 0}@media(max-width:920px){main{grid-template-columns:100%}section,aside{padding:12px}}
</style>
<header><small>P30W-C0-HW0D3　 /　历史复验　 /　切换后 200 ms</small><h1>制动时，哪只轮子跟上了实测？</h1>
<p>右后轮通过 <strong>0 → 3 次</strong>，左后轮通过 <b class="warn">1 → 0 次</b>。四轮共 8/16 项通过。参考线来自上轮逐轴时差与 10 ms 陀螺低通，候选 m57 改动四轮惯量、轴干摩擦与接触阻抗比。</p></header>
<nav id="events"></nav>
<main><section>
<div class="line"><h2 id="name"></h2><span>● 实测　<b class="amber">┄ 前版</b>　<b class="teal">━ m57</b></span></div>
<div id="trace"></div><div class="bar"><label for="slider">板时采样</label><input id="slider" type="range" min="0" max="99" value="15"><output id="time"></output></div>
<div id="read"></div><hr>
<div class="line"><h2>后轮支撑与滑移</h2><div><button id="left">左后</button> <button id="right">右后</button></div></div>
<small>仿真法向力 / N　 ·　0.5 ms 每步</small><div id="force"></div>
<small>实测小腿力矩 / N·m　 ·　仅作对照</small><div id="tau"></div>
<div id="notes"></div>
</section>
<aside><h2>逐轴误差</h2><p><small>点轴名切换曲线。RMSE 按实测板时计算。腿位 rad，轮速及陀螺 rad/s。</small></p><div class="scroller"><table><thead><tr><th>轴</th><th>前版</th><th>m57</th><th>变化</th><th>筛查</th></tr></thead><tbody id="matrix"></tbody></table></div>
<p id="side"></p><small>初筛上限为腿位 0.02、轮速 0.15、陀螺 0.05。标记“失守”表示由通过转超限。</small></aside></main>
<footer>四段历史事件均已见过。实测位置到达量程边缘的右后轮用原始速度比较。前版与候选从相同切换前信息自主运行，未用后续反馈修正。没有独立实测接触力和绝对滑速。开发事件 D1L、D1R、CL2、CR1 未列入复验。</footer>
<script id="data" type="application/json">@@DATA@@</script>
<script>
const G=id=>document.getElementById(id), D=JSON.parse(G('data').textContent), num=(n,k=4)=>n===null?'—':n.toFixed(k)
let key='D2L',axis=15,rear=1
const labels=['左前','右前','左后','右后'],type=['髋','大腿','小腿','轮'],color=['#182d40','#c57326','#00786a']
function label(i){return i<16?labels[i%4]+type[Math.floor(i/4)]:'陀螺 '+'XYZ'[i-16]}
function plot(id,t,series,at,ht){
 const y=series.filter(Boolean).flat(),lo=Math.min(0,...y),hi=Math.max(0.0001,...y),X=x=>56+x*2.61,Y=v=>10+(hi-v)*(ht-38)/(hi-lo)
 let svg='<svg viewBox="0 0 600 '+ht+'" class="chart" aria-hidden="true" font-size="13" fill="#526677">'
 function line(x,a,u,b,c){return '<path stroke="'+c+'" d="M'+x+' '+a+' L'+u+' '+b+'"/>'}
 for(let n of [lo,(lo+hi)/2,hi])svg+=line(56,Y(n),578,Y(n),'#dfe8e5')+'<text x="49" y="'+(Y(n)+5)+'" text-anchor="end">'+num(n,hi-lo>20?0:2)+'</text>'
 for(let x of [0,20,40,80,120,160,200])svg+='<text x="'+X(x)+'" y="'+(ht-6)+'" text-anchor="middle">'+x+'</text>'
 for(let i of [1,2,0]){let a=series[i];if(!a)continue
 svg+='<polyline stroke="'+color[i]+'" fill="none" stroke-width="'+(i===0?1.4:2.2)+'" stroke-dasharray="'+(i===1?'5 3':'none')+'" points="'+a.map((v,k)=>X(t[k])+','+Y(v)).join(' ')+'"/>'
 if(i===0)svg+=a.map((v,k)=>'<circle fill="'+color[0]+'" r="1.9" cx="'+X(t[k])+'" cy="'+Y(v)+'"/>').join('')}
 G(id).innerHTML=svg+line(X(at),6,X(at),ht-27,'#953654')+'</svg>'
}
function read(){
 let d=D[key],t=axis<16?d.t:d.ti,j=+G('slider').value,stamp=t[j],s=d.s[axis],u=axis<12?'rad':'rad/s'
 plot('trace',t,s,stamp,218)
 G('time').textContent=num(stamp,2)+' ms'
 G('read').innerHTML='实测 '+num(s[0][j])+'　<span class="amber">前版 '+num(s[1][j])+'</span>　<strong>m57 '+num(s[2][j])+'</strong> '+u+'<br>候选减实测 '+num(s[2][j]-s[0][j])+' '+u
 plot('force',Array.from({length:400},(_,i)=>i/2),[null,...d.N[rear]],stamp,133)
 plot('tau',d.t,[d.calf[rear]],stamp,126)
}
function setAxis(i){let stamp=(axis<16?D[key].t:D[key].ti)[+G('slider').value];axis=i;if(i<16&&i%4>=2)rear=i%4-2;draw(stamp)}
function draw(stamp){
 let d=D[key],t=axis<16?d.t:d.ti
 G('slider').max=t.length-1;G('slider').value=t.reduce((j,v,i)=>Math.abs(v-stamp)<Math.abs(t[j]-stamp)?i:j,0)
 G('name').textContent=key+' · '+label(axis)+' / '+(axis<12?'rad':'rad/s')
 document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===key))
 G('matrix').innerHTML=d.rows.map(([name,a,b,p,q],i)=>'<tr class="'+(i===axis?'sel':'')+'"><td><button title="'+name+'" onclick="setAxis('+i+')">'+label(i)+'</button></td><td>'+num(a)+'</td><td>'+num(b)+'</td><td class="'+(b>a?'warn':'pass')+'">'+(b>a?'+':'')+num(b-a)+'</td><td class="'+(q?'pass':'warn')+'">'+(q?(p?'通过':'新增'):(p?'失守':'超限'))+'</td></tr>').join('')
 G('side').textContent='本次共 '+d.rows.filter(r=>r[2]>r[1]).length+' 项误差增大，含通过项。'
 let a=d.contact[0][rear],b=d.contact[1][rear]
 G('left').setAttribute('aria-pressed',!rear);G('right').setAttribute('aria-pressed',!!rear)
 G('notes').innerHTML='<b>'+labels[rear+2]+'</b>首次模拟载荷超过 1 N 的时刻为 '+num(a[0],1)+' → '+num(b[0],1)+' ms。小腿实测力矩连续两包绝对值 ≥15 N·m 的首包为 '+num(b[1],2)+' ms。两者之差不能当作接地延迟。<br>载荷加权滑速 RMS（m/s）　纵向 '+num(a[2])+' → '+num(b[2])+'，侧向 '+num(a[3])+' → '+num(b[3])+'。'
 read()
}
for(let [k,n] of Object.entries({D2L:'左转',D2R:'右转',CL3:'低速左转',CR2:'低速右转'})){
 let b=document.createElement('button');b.dataset.id=k;b.textContent=k+' · '+n;b.onclick=()=>{key=k;draw(30)};G('events').append(b)}
G('left').onclick=()=>setAxis(14);G('right').onclick=()=>setAxis(15);G('slider').oninput=read;draw(30)
</script></html>"""
if __name__=='__main__':Path(sys.argv[2]).write_text(render(Path(sys.argv[1])),encoding='utf8')
