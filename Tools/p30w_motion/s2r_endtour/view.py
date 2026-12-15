"""A portable dashboard built only from the seven scored CSVs and optional clock summary."""

import csv
import json
from pathlib import Path

# Leave source paths, session names, actions and all image payloads outside the page.
_FIELDS = {
    "场景": "label family mode next_mode complete first_ms release_ms move_ms end_ms stations "
            "outcome fault_ms zero_ms quiet_ms travel_mm metres old_reason dispatch horizon_ms "
            "forecast_ms slack_ms forecast_error_ms old_first_ms old_end_ms old_complete",
    "工单": "job mode end_ms complete ms acks steps stations reason endpoint_mm endpoint_deg",
    "站点": "job station capture accepted decision",
    "逐轴": "job axis samples min_q max_q peak_speed end_speed peak_target_speed peak_kp peak_kd",
    "相机": "pairs delivered pending max_age_ms tape_exhausted",
    "轨迹": "ticks max_x_m max_y_m max_yaw_rad max_gyro_rad_s received",
    "交接": "checked_states home_inflight release_age_ms second_ticks second_pairs",
}
_TEXT = frozenset("site arm label family mode next_mode reason old_reason outcome axis name".split())


def _read(path: Path, columns: str):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            item = {}
            for key in columns.split():
                val = row[key]
                if val in ("", None, "None"):
                    item[key] = None
                elif key in _TEXT:
                    item[key] = val
                elif val in ("True", "False"):
                    item[key] = int(val == "True")
                else:
                    item[key] = float(val) if any(c in val for c in ".eE") else int(val)
            yield item


def _collect(root: Path):
    grouped = {}
    names = {"工单": "jobs", "站点": "stops", "逐轴": "axes", "相机": "camera",
             "轨迹": "track", "交接": "seam"}
    for name, columns in _FIELDS.items():
        path = root / "评估" / (name + ".csv")
        for item in _read(path, "site arm " + columns):
            key = item["site"], item["arm"]
            if name == "场景":
                if key in grouped or key[1] not in ("legacy", "full", "cut"):
                    raise ValueError("场景重复或方案未知")
                grouped[key] = dict(item, jobs=[], stops=[], axes=[])
            else:
                target = grouped[key]
                slot = names[name]
                del item["site"], item["arm"]
                if slot in ("jobs", "stops", "axes"):
                    target[slot].append(item)
                elif slot in target:
                    raise ValueError(name + "记录重复")
                else:
                    target[slot] = item
    scenes = []
    for key, item in sorted(grouped.items()):
        if not all(item.get(s) for s in ("jobs", "camera", "track", "seam")):
            raise ValueError("场景缺少核验记录")
        item["jobs"].sort(key=lambda j: j["job"])
        item["stops"].sort(key=lambda s: s["capture"])
        expected = {j["job"] for j in item["jobs"]}
        if (len(expected) != len(item["jobs"]) or len(item["axes"]) != 16 * len(expected)
                or any(len({x["axis"] for x in item["axes"] if x["job"] == k}) != 16
                       for k in expected)):
            raise ValueError("逐轴表与工单不一致")
        scenes.append(item)
    if not scenes:
        raise ValueError("无可用场景")
    summary = root / "时钟" / "汇总.csv"
    clock = list(_read(summary, "name pairs late p95 maximum")) if summary.is_file() else []
    return {"scenes": scenes, "clock": clock}


def render(root: Path) -> str:
    payload = json.dumps(_collect(root), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return _PAGE.replace("__DATA__", payload)


_PAGE = r"""<!doctype html>
<html lang="zh-CN" data-type="software">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="page-type" content="software">
<meta name="site-kind" content="software">
<meta name="description" content="在同一布局下核对 P30W 两轮巡检、识别时限和关节反馈。仅供离线仿真复核。">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>P30W · 长程返航对照</title>
<style>
:root{--ink:#142f34;--muted:#50676b;--line:#d5dfdc;--paper:#fff;--soft:#f3f6f4;--teal:#006c62;--mint:#d7f1e8;--amber:#925000;--stop:#ae3925;--blue:#235d8f}
*{box-sizing:border-box}
body{margin:0;background:var(--soft);color:var(--ink);font:15px/1.6 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,header>div,footer{width:min(1184px,94%);margin:auto}
main{padding-top:24px}
header{background:var(--ink);color:white}
.row,header>div,.head,.keys,.mode{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header>div,.head{justify-content:space-between}
header>div{min-height:58px}
.logo{font-size:16px;font-weight:750;letter-spacing:.045em}
.logo:before{content:"";display:inline-block;width:19px;height:15px;transform:skew(-19deg);background:repeating-linear-gradient(90deg,#67dac2 0 4px,transparent 4px 7px);margin-right:12px;vertical-align:-1px}
header small{color:#c2dcda}
button,select,input{font:inherit;color:inherit;cursor:pointer}
button,select{min-height:44px;padding:7px 13px;border:1px solid var(--line);border-radius:7px;background:white;transition:background .14s,border-color .14s}
button:hover,select:hover{border-color:var(--teal);background:#e8f5ef}
button:active{transform:translateY(1px)}
button[aria-pressed=true]{color:white;border-color:var(--teal);background:var(--teal)}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:3px solid #c76c09;outline-offset:3px}
.skip{position:absolute;left:12px;top:-70px;background:white;padding:9px 16px;color:var(--ink);z-index:3}
.skip:focus{top:10px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,3vw,35px);line-height:1.3;letter-spacing:-.04em}
h2{font-size:20px;letter-spacing:-.03em}
h3{font-size:17px}
small,.muted,footer{font-size:13px;color:var(--muted)}
strong,b{font-weight:680}
b.title{display:block;font-size:21px}
a{color:var(--teal)}
.intro{margin-bottom:16px}
.intro p{margin-top:6px}
.summary{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid var(--line);padding:16px 0;margin:18px 0 22px}
.summary div{padding:0 24px;border-left:1px solid var(--line)}
.summary div:first-child{padding-left:0;border:0}
.summary strong{display:block;font:650 29px/1.4 system-ui;font-variant-numeric:tabular-nums;letter-spacing:-.04em}
.summary span{font-size:14px}
.complete,.pos{color:var(--teal)}
.deferred{color:var(--amber)}
.bad,.neg,.image_deadline{color:var(--stop)}
.grid{display:grid;grid-template-columns:minmax(288px,.82fr) minmax(0,2fr);gap:18px;align-items:start}
.panel{min-width:0;background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:22px}
aside.panel{padding:18px}
.panel+.wide,.wide,footer{margin-top:18px}
#sites{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px;margin-top:16px}
#sites button{font:bold 14px/1.28 ui-monospace,monospace;min-height:47px;padding:3px 1px}
#sites button i{display:block;height:3px;border-radius:2px;margin:5px 10px 0;background:var(--ink)}
#sites button[aria-pressed=true] i{background:white!important}
#sites .ok{background:var(--teal)}#sites .gain{background:#4589bf}#sites .stop{background:#cf4c2b}#sites .wait{background:#bd7808}
#sites .gain:after{content:"+";position:relative;left:24px;bottom:21px;color:var(--blue)}
#sites [aria-pressed=true] .gain:after{color:white}
.keys{font-size:12px;gap:5px 12px;margin-top:12px;color:var(--muted)}
.keys span:before{content:"";display:inline-block;width:11px;height:4px;margin-right:5px;vertical-align:middle;background:var(--teal)}
.keys span:nth-child(2):before{background:#4589bf}.keys span:nth-child(3):before{background:#cf4c2b}.keys span:nth-child(4):before{background:#bd7808}
#focusTitle{font-size:21px}
#outcome{font-size:16px;font-weight:700}
#arms,#jobs{gap:6px}
#arms button,#jobs button{font-size:14px}
#arms{margin:12px 0}
#arms button:only-child{min-height:44px;background:var(--mint);color:var(--teal);border-color:transparent}
#change{font-size:14px;color:var(--muted)}
.readout{margin:12px 0 6px;border-top:1px solid var(--line);padding-top:12px}
#remain{font-size:24px;line-height:1.35;letter-spacing:-.025em}
#phase{font-weight:600}
.chart{display:grid;grid-template-columns:46px minmax(0,1fr);align-items:center;gap:8px 9px;margin-top:14px}
.chart>span{font-size:13px;color:var(--muted)}
.axis,.line{position:relative}
.axis{display:flex;justify-content:space-between;color:var(--muted);font:12px/1.3 ui-monospace,monospace}
.line{background:#edf1f1;height:25px;border-radius:4px}
.line b{position:absolute;top:0;height:100%;background:#85979d;border-radius:4px}
.line b:nth-child(2){opacity:.65;border-left:2px solid white}
.line.current b{background:var(--teal)}
.line.current b:nth-child(2){background:#297eaa;opacity:1}
.tick,.pin,.mark{position:absolute;display:block;pointer-events:none;transform:translateX(-50%)}
.tick{top:7px;width:10px;height:10px;border-radius:50%;border:2px solid white;background:#0b5049}
.pin{width:2px;height:38px;top:-7px;background:#172f36}
.pin:before{content:"";display:block;width:8px;height:8px;background:inherit;margin-left:-3px;transform:rotate(45deg)}
.mark{height:100%;border-left:2px dashed #bb5a21}
.scrub{min-width:0;position:relative;height:24px;display:flex;align-items:center}
.scrub::before{position:absolute;left:0;right:0;top:10px;content:"";height:4px;background:#d7e3e0;border-radius:4px}
#slider{flex:none;position:relative;appearance:none;min-width:0;height:24px;background:none;margin:0 0 0 -7px;accent-color:var(--teal)}
#slider::-webkit-slider-runnable-track{height:5px;background:var(--track);border-radius:5px}
#slider::-webkit-slider-thumb{appearance:none;width:14px;height:14px;margin-top:-4.5px;background:var(--teal);border:2px solid #e6f5ed;box-shadow:0 0 0 1px var(--teal);border-radius:50%}
#slider::-moz-range-track{height:5px;background:var(--track);border-radius:5px}
#slider::-moz-range-thumb{height:10px;width:10px;background:var(--teal);border:2px solid white;border-radius:50%}
#player{padding:4px 12px;min-width:92px;border:0;border-radius:7px;background:var(--ink);color:white}
#player:hover{background:var(--teal)}
#receipt{margin-top:6px}
#note{margin-top:14px}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pills button{background:var(--soft);font-size:13px;padding:4px 9px}
.pills button:hover{background:var(--mint)}
#fault{color:var(--stop);background:#ffefe8}
#budget{margin-top:15px;padding:13px 15px;background:#eff6f3;border-radius:7px}
#budget.badbox{background:#fff6e7}
#budget .row{align-items:baseline;gap:4px 16px}
#budget strong{font-size:18px}
#facts,.jobspec{margin:12px 0 8px}
#facts{display:flex;gap:6px 18px;flex-wrap:wrap;font-size:13px}
#stations{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
#stations button{text-align:left;font-size:13px;padding:6px 10px}
#stations button span{display:block;font-weight:600}
#stations button.past{background:#e7f5f0;border-color:#badfd3}
#stations button[aria-current=true]{border-color:var(--teal)}
#stations button.bad{background:#fff0ed}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:right;white-space:nowrap;border-bottom:1px solid var(--line);padding:10px 9px}
th{font-size:13px;color:var(--muted);font-weight:500}
th:first-child,td:first-child{text-align:left;padding-left:0}
.scroll{overflow-x:auto;max-width:100%}
[hidden]{display:none!important}
#shafts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:16px}
#shafts button{text-align:left;padding:9px 12px;font-size:14px}
#shafts b{float:right}
#shafts i{display:block;height:4px;border-radius:3px;background:#e6efeb;margin-top:6px}
#shafts i span{display:block;height:4px;border-radius:3px;background:var(--teal)}
#shafts [aria-pressed=true] i{background:#0e8375}
#shafts [aria-pressed=true] i span{background:white}
#detail{margin-top:12px;padding-top:12px;border-top:1px solid var(--line);overflow-wrap:anywhere}
#clock{margin-top:16px}
footer{padding-bottom:26px}
@media(max-width:1050px){
.grid{grid-template-columns:280px minmax(0,1fr)}
#sites .gain:after{display:none}
#sites{gap:5px}
#stations button{padding:6px}
}
@media(max-width:850px){
.grid{grid-template-columns:1fr}
#selected{grid-row:1}
#sites{grid-template-columns:repeat(8,minmax(0,1fr))}
#shafts{grid-template-columns:repeat(2,minmax(0,1fr))}
.summary div{padding:0 13px}
}
@media(max-width:600px){
body{font-size:14px}
main,header>div,footer{width:calc(100% - 28px)}
header>div{min-height:50px}
.logo{font-size:14px}
header small{font-size:12px}
main{padding-top:18px}
h2,#focusTitle{font-size:18px}
.summary{grid-template-columns:repeat(2,1fr);gap:12px 0;padding:12px 0;margin:12px 0 16px}
.summary div:nth-child(odd){padding-left:0;border:0}
.summary strong{font-size:24px}
.summary span,.summary small{font-size:12px}
.panel,aside.panel{padding:14px}
#sites{grid-template-columns:repeat(4,minmax(0,1fr))}
#arms button{padding:5px 8px;font-size:13px}
#arms:has(button:nth-child(3)){display:grid;grid-template-columns:repeat(3,1fr)}
#arms:has(button:nth-child(3)) button{padding:5px 2px}
#arms:has(button:nth-child(3)) .period{display:block;font-size:12px}
#arms:has(button:nth-child(3)) .dot{display:none}
#budget{padding:10px}
#remain{font-size:20px}
#phase{font-size:13px}
.chart{grid-template-columns:32px minmax(0,1fr);gap:7px}
#stations,#shafts{grid-template-columns:repeat(2,minmax(0,1fr))}
#shafts button{padding:8px;font-size:13px}
#stations button{padding:6px 9px}
#shafts b{font-size:12px}
.head,.row{gap:8px}
.readout{align-items:flex-start}
#controls th:nth-child(3),#controls td:nth-child(3),#controls th:nth-child(5),#controls td:nth-child(5){display:none}
td,th{font-size:12px;padding:9px 4px}
#controls button{padding:4px 8px}
}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<a href="#selected" class="skip">跳到所选场景</a>
<header><div><div class="logo">P30W　巡检复核</div><small>离线仿真　/　只读</small></div></header>
<main>
<div class="head intro">
  <div><h1>长程返航对照</h1><p class="muted">同一场景连续执行两轮巡检，每轮三站。识别超期和主动暂缓分别计数。</p></div>
  <div class="row"><label for="site">选择场景</label><select id="site"></select></div>
</div>
<div id="summary" class="summary" aria-label="同图主试验汇总"></div>
<div class="grid">
<aside class="panel">
  <div class="head"><h2>场景索引</h2><small id="scope"></small></div>
  <div id="sites"></div>
  <div class="keys"><span>两轮返航</span><span>新增完成</span><span>中止</span><span>暂缓</span></div>
  <p class="muted" id="note"></p>
</aside>
<section class="panel" id="selected" tabindex="-1">
  <div class="head"><h2 id="focusTitle"></h2><div id="outcome" role="status"></div></div>
  <div class="row" id="arms" role="group" aria-label="试验条件"></div>
  <p id="change"></p>
  <div class="head readout">
    <div><small>识别预算剩余</small><b class="title" id="remain"></b></div>
    <div style="text-align:right"><small id="at"></small><div id="phase"></div></div>
  </div>
  <div class="chart">
    <span>时刻</span><div class="axis" id="ticks"></div>
    <span>旧版</span><div class="line" id="prior"></div>
    <span>新版</span><div class="line current" id="now"></div>
    <span>回看</span><div class="scrub"><input id="slider" type="range" min="0" step="1" aria-label="仿真时刻，单位毫秒"></div>
  </div>
  <div class="pills"><button type="button" id="player">回放时钟</button><div id="steps" class="pills"></div></div>
  <div id="budget"></div>
  <div id="facts"></div>
  <div class="pills" id="stations"></div>
  <p id="receipt" class="muted"></p>
</section>
</div>
<section class="panel wide">
  <div class="head"><h2>短时与断图对照</h2><small>单击场景查看相同布局下的变化</small></div>
  <p class="muted">短时试验采用 15 分钟识别预算。断图试验按 20 分钟派单，在 15 分钟处截断输入，决策时不预告故障。</p>
  <div class="scroll"><table id="controls"><thead><tr><th>场景</th><th>条件</th><th>估计余量</th><th>对照结果</th><th>结束时刻</th><th>完整时钟</th></tr></thead><tbody></tbody></table></div>
  <div id="clock"></div>
</section>
<section class="panel wide" id="motion">
  <div class="head"><h2 id="motionTitle">关节反馈</h2>
    <div class="row" id="jobs" role="group" aria-label="查看哪一轮"></div>
  </div>
  <div class="head jobspec"><p id="jobInfo"></p><select id="metric" aria-label="关节指标">
    <option value="peak_speed">峰值角速度 · rad/s</option><option value="end_speed">末帧角速度 · rad/s</option>
    <option value="peak_target_speed">MIT 目标速度峰值 · rad/s</option>
    <option value="min_q">最小角位置 · rad</option><option value="max_q">最大角位置 · rad</option>
  </select></div>
  <div id="shafts" role="group" aria-label="逐轴指标"></div>
  <div id="detail"></div>
  <p class="muted">条长按当轮最大绝对值缩放。速度峰值取绝对值，末帧速度和角位置保留方向。拖动时钟不会改变整轮统计。</p>
</section>
<footer>依据本次评估的场景、工单、站点、相机、轨迹、交接和逐轴记录复核。混合架构与 GPTAgent 均使用离线提案。未连接实机，未调用在线模型。</footer>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>
'use strict';
const {scenes,clock}=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id), txt=(id,value)=>{$(id).textContent=value};
const escape=s=>String(s??'—').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const num=(v,n=1)=>v==null?'—':v.toFixed(n);
const sec=v=>v==null?'—':num(v/1000)+' 秒';
const signed=v=>v==null?'—':(v>0?'+':'')+sec(v);
const mm=t=>t==null?'—':(t<0?'−':'')+String(Math.floor(Math.abs(t)/60000)).padStart(2,'0')+':'+
  String(Math.floor(Math.abs(t)/1000)%60).padStart(2,'0');
const stamp=t=>t==null?'—':mm(t)+'.'+String(Math.abs(t)%1000).padStart(3,'0').slice(0,2);
const label={complete:'两轮返航',deferred:'暂缓第二轮',image_deadline:'图像超期',action_timeout:'动作超时'};
const kinds={full:'完整时钟',legacy:'短时预算',cut:'断图试验'};
const modes={hybrid:'混合架构',gpt:'GPTAgent'};
const status=o=>label[o]||'异常中止';
const cls=o=>o==='complete'?'complete':o==='deferred'?'deferred':'bad';
const done=r=>r.complete===2&&r.stations===6&&r.outcome==='complete';
const sites=[...new Set(scenes.map(r=>r.site))].sort();
const full=scenes.filter(r=>r.arm==='full'), controls=scenes.filter(r=>r.arm!=='full');
const lookup=(key,a)=>scenes.find(r=>r.site===key&&r.arm===a);
const mainFor=key=>lookup(key,'full')||lookup(key,'legacy')||lookup(key,'cut');
const initial=sites.includes('V708')?'V708':sites[0];
const data=full.length?full:sites.map(mainFor);
let active,job,axis,selectedStop=null;
const button=(name,attrs='')=>'<button type="button" '+attrs+'>'+name+'</button>';
const byId=(id,fn)=>$(id).addEventListener('click',e=>{const target=e.target.closest('button');if(target)fn(target)});
const rows=(headers,records)=>'<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+
  '</tr></thead><tbody>'+records.map(r=>'<tr>'+r.map(cell=>'<td>'+cell+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
function summary(){
 const old=data.filter(r=>r.old_complete===2).length, complete=data.filter(done).length;
 const overdue=data.filter(r=>r.outcome==='image_deadline').length, wait=data.filter(r=>r.outcome==='deferred').length;
 const n=data.length, net=complete-old;
 const metrics=[
 ['旧版两轮返航',old+' / '+n,'原 15 分钟时钟',''],
 ['新版两轮返航',complete+' / '+n,full.length?'净变化 '+(net>0?'+':'')+net+' 个场景':'仅已导出的对照','complete'],
 ['图像超期',overdue,'触发停车',overdue?'bad':''],
 ['暂缓第二轮',wait,'首轮已结束',wait?'deferred':'']];
 $('summary').innerHTML=metrics.map(([title,v,detail,style])=>'<div><span>'+title+'</span><strong class="'+style+'">'+v+'</strong><small>'+detail+'</small></div>').join('');
 const oldStops=data.filter(r=>r.old_reason==='image_deadline');
 txt('note',full.length?'主试验覆盖 '+new Set(data.map(r=>r.family)).size+' 类布局。旧版超期的 '+oldStops.length+' 图中，新版有 '+oldStops.filter(done).length+' 图完成两轮。下方对照单列。':'草案仅包含对照记录。');
 txt('scope',sites.length+' 张图');
 $('site').innerHTML=sites.map(s=>'<option>'+escape(s)+'</option>').join('');
 $('sites').innerHTML=sites.map(key=>{
   const r=mainFor(key),code=done(r)?r.old_complete===2?'ok':'gain':r.outcome==='deferred'?'wait':'stop';
   const desc=escape(key+' '+r.label+' · '+status(r.outcome)+(code==='gain'?'，新增完成':''));
   return button(escape(key)+'<i class="'+code+'"></i>','data-site="'+escape(key)+'" aria-label="'+desc+'" title="'+desc+'"');
 }).join('');
 $('controls').tBodies[0].innerHTML=controls.map(r=>{
   const f=lookup(r.site,'full');
   const cells=[button(escape(r.site),'data-site="'+escape(r.site)+'" data-arm="'+r.arm+'" aria-label="查看 '+escape(r.site)+' '+kinds[r.arm]+'"'),
    r.arm==='legacy'?'15 分钟':'断图',signed(r.slack_ms),'<b class="'+cls(r.outcome)+'">'+status(r.outcome)+'</b>',stamp(r.end_ms),f?status(f.outcome):'—'];
   return '<tr>'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }).join('');
 if(clock.length){
  const periods={all:'全部时段',prefix:'前 15 分钟',tail:'延长段'};
  $('clock').innerHTML='<h3>识别计时</h3><p class="muted">按图像对计数。全段包含前段和延长段，超期图像对与仿真中止场次分开统计。</p>'+
    rows(['时段','图像对','超期对','P95 毫秒','最长毫秒'],clock.map(r=>[periods[r.name]||'—',r.pairs,r.late,num(r.p95==null?null:r.p95/1e6,2),num(r.maximum==null?null:r.maximum/1e6,2)]));
 }
}
function select(site,arm){
 pause();
 active=arm?lookup(site,arm):mainFor(site);
 const r=active;
 $('site').value=site;
 for(const b of $('sites').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.site===site);
 txt('focusTitle',site+'　'+r.label);
 txt('outcome',status(r.outcome));
 $('outcome').className=cls(r.outcome);
 $('arms').innerHTML=['full','legacy','cut'].map(k=>lookup(site,k)).filter(Boolean).map(x=>
  button(kinds[x.arm]+'<span class=dot> · </span><span class=period>'+(x.horizon_ms/60000)+' 分钟</span>','data-arm="'+x.arm+'" aria-pressed="'+(x===r)+'"')).join('');
 txt('change','旧版 '+status(r.old_reason)+'，结束于 '+stamp(r.old_end_ms)+'　/　新版 '+status(r.outcome)+'，结束于 '+stamp(r.end_ms));
 const limit=Math.max(r.horizon_ms,r.end_ms,r.old_end_ms);
 const pct=v=>100*v/limit+'%';
 const bar=(start,finish)=>finish>start?'<b style="left:'+pct(start)+';width:'+pct(finish-start)+'"></b>':'';
 const mark=t=>'<i class="mark" style="left:'+pct(t)+'"></i>';
 const lane=(first,end)=>bar(0,first??end)+bar(first??end,end);
 const stop=r.arm==='cut'?900000:r.horizon_ms;
 $('prior').innerHTML=lane(r.old_first_ms,r.old_end_ms)+mark(900000);
 $('now').innerHTML=lane(r.first_ms,r.end_ms)+mark(stop)+
  r.stops.map(x=>'<i class="tick" style="left:'+pct(x.decision??x.capture)+'"></i>').join('')+'<i class="pin" id="cursor"></i>';
 $('ticks').innerHTML=[0,.25,.5,.75,1].map(v=>'<span>'+mm(limit*v)+'</span>').join('');
 $('slider').max=r.end_ms;
 $('slider').style.width='calc('+pct(r.end_ms)+' + 14px)';
 const steps=[['首轮返航',r.first_ms,'jumpHome'],['第二轮放行',r.release_ms,'release'],
  ['输入截断',r.arm==='cut'&&r.end_ms>=900000?900000:null,'breakAt'],['触发保护',r.fault_ms,'fault'],['结束',r.end_ms,'finish']];
 $('steps').innerHTML=steps.filter(([name,t,key])=>t!=null&&!(key==='finish'&&t===r.first_ms)).map(([name,t,key])=>button(name+' '+stamp(t),'data-time="'+t+'" id="'+key+'"')).join('');
 const slack=r.slack_ms;
 $('budget').className=r.dispatch===0?'badbox':'';
 const reserve=r.forecast_ms==null?null:r.horizon_ms-r.forecast_ms-slack;
 const handoff=r.forecast_ms==null?null:r.forecast_ms-2*r.first_ms;
 const tip=r.dispatch==null?'未到复派检查点':r.dispatch?'首轮返航后允许复派':'首轮返航后暂缓复派';
 $('budget').innerHTML='<div class="row"><strong>'+tip+'</strong><b class="'+(slack<0?'neg':'pos')+'">估计余量 '+signed(slack)+'</b>'+
  '<span>预计结束 '+stamp(r.forecast_ms)+'</span></div>'+
  (r.forecast_ms==null?'':'<small>按首轮 '+sec(r.first_ms)+' 估算两轮，交接 '+sec(handoff)+'，另留 '+sec(reserve)+'。'+
  (r.forecast_error_ms==null?'':r.forecast_error_ms===0?'实际与预计一致。':'实际结束比预计'+(r.forecast_error_ms>0?'晚 ':'早 ')+sec(Math.abs(r.forecast_error_ms))+'。')+'</small>')+
  (r.fault_ms==null?'':'<div class="bad">保护触发后，指令回零 '+num(r.zero_ms,0)+' ms，停止活动 '+num(r.quiet_ms,0)+' ms，最大偏移 '+num(r.travel_mm,2)+' mm。</div>');
 const facts=['行程 '+num(r.metres)+' m','签收 '+r.stations+' / 6 站','图像交付 '+r.camera.delivered+' / '+r.camera.pairs+' 对',
  '结束时待交付 '+r.camera.pending+' 对','轨迹 '+r.track.ticks+' 帧','交接复核 '+r.seam.checked_states+' 项'];
 if(r.seam.release_age_ms!=null)facts.push('放行时图像时差 '+num(r.seam.release_age_ms)+' ms');
 $('facts').innerHTML=facts.map(x=>'<span>'+x+'</span>').join('');
 $('stations').innerHTML=r.stops.map((s,i)=>button('<span>第'+s.job+'轮　站 '+s.station+'</span>'+stamp(s.decision??s.capture)+(s.accepted?' 签收':' 未签收'),
   'data-i="'+i+'" data-time="'+(s.decision??s.capture)+'"')).join('');
 $('jobs').innerHTML=r.jobs.map(j=>button('第 '+j.job+' 轮','data-job="'+j.job+'"')).join('');
 txt('motionTitle',r.site+' · 16 轴反馈');
 selectedStop=null;
 seek(r.end_ms);
 setJob(r.jobs.at(-1).job);
}
function seek(t){
 const r=active;
 $('slider').value=t;
 const pct=100*t/r.end_ms+'%';
 $('slider').style.setProperty('--track','linear-gradient(to right,var(--teal) '+pct+', #93bbb3 '+pct+')');
 $('cursor').style.left=100*t/Math.max(r.horizon_ms,r.end_ms,r.old_end_ms)+'%';
 const left=r.horizon_ms-t;
 $('remain').className='title'+(left<0?' bad':'');
 txt('remain',left<0?'超出 '+stamp(-left):stamp(left));
 txt('at','回看 '+stamp(t)+' / '+stamp(r.end_ms));
 const phase=r.fault_ms!=null&&t>=r.fault_ms?'已触发保护':t===r.end_ms?status(r.outcome):
   r.first_ms==null||t<r.first_ms?'首轮执行中':r.release_ms==null||t<r.release_ms?'返航交接中':'第二轮执行中';
 txt('phase',phase);
 $('slider').setAttribute('aria-valuetext',phase+'，'+sec(t)+'，预算剩余 '+sec(left));
 for(const b of $('stations').querySelectorAll('button')){
    const s=r.stops[+b.dataset.i];
    b.className=s.accepted?(+b.dataset.time<=t?'past':''):'bad';
    b.setAttribute('aria-current',+b.dataset.i===selectedStop);
 }
 const s=r.stops[selectedStop];
 txt('receipt',s?'第 '+s.job+' 轮站 '+s.station+'　采图 '+stamp(s.capture)+'　判定 '+stamp(s.decision)+'　'+(s.accepted?'已签收':'未签收'):
  '时钟按 60 倍速回放。虚线标记输入时限，圆点标记站点。点击站点核对采图和判定时刻。');
}
const jointName=axis=>{
 const [leg,part]=axis.split('_');
 const a={FL:'左前',FR:'右前',RL:'左后',RR:'右后'}[leg],b={hip:'髋',thigh:'大腿',calf:'小腿',foot:'轮'}[part];
 return a&&b?a+b:axis;
};
function setJob(n){
 job=n;
 const j=active.jobs.find(item=>item.job===n);
 for(const b of $('jobs').querySelectorAll('button'))b.setAttribute('aria-pressed',+b.dataset.job===job);
 txt('jobInfo',(modes[j.mode]||'—')+'　'+sec(j.ms)+'　签收 '+j.stations+' 站　'+(j.complete?'已返航':'未返航')+
   '　终点偏差 '+num(j.endpoint_mm)+' mm / '+num(j.endpoint_deg,2)+'°');
 drawAxes();
}
function drawAxes(){
 const metric=$('metric').value, list=active.axes.filter(a=>a.job===job);
 if(!list.some(a=>a.axis===axis))axis=list[0].axis;
 const top=Math.max(...list.map(a=>Math.abs(a[metric]??0)));
 $('shafts').innerHTML=list.map(a=>{
  const amount=a[metric],width=top?100*Math.abs(amount??0)/top:0;
  return button('<b>'+num(amount,3)+'</b>'+escape(jointName(a.axis))+'<i><span style="width:'+width+'%"></span></i>',
    'data-axis="'+escape(a.axis)+'" title="'+escape(a.axis)+'"');
 }).join('');
 showAxis(axis);
}
function showAxis(name){
 axis=name;
 const a=active.axes.find(row=>row.job===job&&row.axis===name);
 for(const b of $('shafts').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.axis===name);
 txt('detail',jointName(name)+' · '+name+'　'+a.samples+' 帧　位置 '+num(a.min_q,3)+' 至 '+num(a.max_q,3)+' rad　反馈峰值 '+
  num(a.peak_speed,3)+' rad/s　目标峰值 '+num(a.peak_target_speed,3)+' rad/s　峰值 Kp / Kd '+num(a.peak_kp)+' / '+num(a.peak_kd));
}
// Only recorded event times are animated. The axes remain per-order summaries.
let frame=null;
function pause(){
 if(frame!=null)cancelAnimationFrame(frame);
 frame=null;
 txt('player','回放时钟');
}
$('player').onclick=()=>{
 if(frame!=null){pause();return}
 const limit=active.end_ms;
 const start=+$('slider').value===limit?0:+$('slider').value;
 const then=performance.now();
 selectedStop=null;
 txt('player','暂停回放');
 const step=now=>{
  const t=Math.min(limit,start+Math.max(0,Math.round((now-then)*60)));
  seek(t);
  if(t===limit)pause();
  else frame=requestAnimationFrame(step);
 };
 frame=requestAnimationFrame(step);
};
function pick(b){
 select(b.dataset.site,b.dataset.arm);
 const box=$('selected').getBoundingClientRect();
 if(box.top<0||box.top>=window.innerHeight*.7)$('selected').scrollIntoView({block:'start'});
}
$('site').onchange=e=>select(e.target.value);
byId('sites',pick);
byId('controls',pick);
byId('arms',b=>{
 const arm=b.dataset.arm;select(active.site,arm);
 $('arms').querySelector('[aria-pressed=true]').focus({preventScroll:true});
});
byId('steps',b=>{pause();selectedStop=null;seek(+b.dataset.time)});
byId('stations',b=>{
 pause();
 selectedStop=+b.dataset.i;
 seek(+b.dataset.time);
 setJob(active.stops[selectedStop].job);
});
byId('jobs',b=>setJob(+b.dataset.job));
byId('shafts',b=>showAxis(b.dataset.axis));
$('metric').onchange=drawAxes;
$('slider').onpointerdown=pause;
$('slider').oninput=e=>{pause();selectedStop=null;seek(+e.target.value)};
summary();
select(initial);
</script>
</body>
</html>
"""
