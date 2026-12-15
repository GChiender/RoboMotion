import {create,map} from './world.js'
const $=s=>document.getElementById(s)
const paths={
 help:'M22 12A10 10 0 1 1 2 12a10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2m0 3h.01',
 pin:'M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
 plus:'M5 12h14M12 5v14',minus:'M5 12h14',close:'M6 6l12 12M6 18 18 6',
 target:'M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 1v5m0 12v5M1 12h5m12 0h5M12 12h.01',
 full:'M3 9V4h6m6 0h6v5M3 15v5h6m6 0h6v-5',pulse:'M2 12h5l3-9 4 18 3-9h5',
 settings:'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0m6 10a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
 route:'M8 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0m14 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0M8 6h10a3 3 0 1 1 0 6H6a3 3 0 1 0 0 6h10',
 pad:'M8 5h8q4 0 5 5l1 7q0 4-4 2l-3-3H9l-3 3q-4 2-4-2l1-7q1-5 5-5M6 11h4m-2-2v4m7-2h.1m2.8-2h.1',
 step:'M5 4v16l11-8ZM19 4v16',reset:'M4 4v6h6M4 10a8 8 0 1 1 1 7',next:'M9 6l6 6-6 6',
 play:'M6 4v16l14-8Z',pause:'M6 4h4v16H6zM14 4h4v16h-4z'
}
function icon(name){
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>'
}
document.querySelectorAll('[data-i]').forEach(el=>el.innerHTML=icon(el.dataset.i))
let sim,info,scene,site,view='follow',samples=[],key='',timer,busy=false,connected=false,dialog=''
const held=new Map()
let selection=0,chain=Promise.resolve(),seen=-1,stamp=-1,noticeTime=0
const get=async path=>{
  const res=await fetch('/'+path,{cache:'no-store',signal:AbortSignal.timeout(2200)})
  if(!res.ok)throw Error(res.status)
  return res.json()
}
function lamp(id,text,tone=''){
  $(id).textContent=text;$(id).className='lamp '+tone
}
function notice(message,sticky=false){
  $('notice').hidden=!message;$('notice').textContent=message
  noticeTime=sticky?Infinity:performance.now()+2800
}
function offline(){
  connected=false;release(false);lamp('online','连接中断','bad')
  $('loading').hidden=false;$('loading').textContent='仿真连接中断，等待本机服务恢复…'
  $('save').hidden=true
  $('play').disabled=$('step').disabled=$('reset').disabled=true
}
function post(op,fields={},keepalive=false){
  if(!sim||!connected)return Promise.resolve()
  const payload={op,generation:sim.generation,...fields}
  const send=async()=>{
    if(payload.generation!==selection&&op!=='reset')return
    if(op==='drive'&&(key!==fields.key||fields.value!==tuning.speed||fields.yaw!==tuning.yaw))return
    const res=await fetch('/command',{method:'POST',headers:{'X-P30W':'sim','Content-Type':'application/json'},
      body:JSON.stringify(payload),signal:AbortSignal.timeout(1600),keepalive})
    if(res.status===409){selection=0;return}
    if(!res.ok)throw Error(res.status)
    if(op==='reset')selection=(await res.json()).generation
  }
  chain=chain.then(send).catch(offline)
  return chain
}
function toggle(id,name,value){
  for(const button of $(id).children){
    const active=button.dataset[name]===String(value)
    button.classList.toggle('active',active);button.setAttribute('aria-pressed',active)
  }
}
function choose(k){
  if(!scene)return
  view=scene.flat?'top':k
  toggle('camera','view',view);scene.view(view)
}
async function reset(mode=sim.mode){
  if(!connected||busy)return
  busy=true
  release(false)
  $('loading').textContent='正在重建仿真场景…';$('loading').hidden=false
  const conf={site:$('site').value,case:mode==='auto'?$('case').value:'clear',mode}
  await post('reset',conf)
  busy=false
}
function play(){
  if(!connected||busy)return
  const driving=held.size>0
  release(false)
  if(driving||sim.status==='running')post('pause')
  else if(sim.status==='paused')post('play')
  else if(sim.status==='finished')reset()
}
// A pointer, a letter and an arrow key can each hold the same direction.
function syncDrive(){
  const keys=new Set([...held.values()].join(''))
  const axis=(a,b)=>keys.has(a)===keys.has(b)?'':keys.has(a)?a:b
  const move=keys.has('w')||keys.has('s')?axis('w','s'):axis('a','d')
  const next=move+axis('q','e')
  for(const b of $('keys').children){
    const active=next.includes(b.dataset.key)
    b.classList.toggle('held',active)
    b.setAttribute('aria-pressed',active)
  }
  if(next===key)return
  key=next
  preview()
  clearInterval(timer)
  if(!key){post('zero',{},true);return}
  const repeat=()=>post('drive',{key,value:tuning.speed,yaw:tuning.yaw})
  repeat()
  timer=setInterval(repeat,110)
}
function press(id,k){
  if(!connected||busy||sim.mode!=='manual'||!['running','paused'].includes(sim.status)||$('dialog').open)return
  held.set(id,k)
  syncDrive()
}
function lift(id){
  if(held.delete(id))syncDrive()
}
function release(stop=true){
  held.clear()
  if(!stop)key=''
  clearInterval(timer)
  syncDrive()
}
function pauseOnHide(){
  release(false)
  if(sim?.status==='running'||sim?.mode==='manual')post('pause',{},true)
}
const tuning={speed:.25,yaw:.5}
const turns=new Map()
const reason={ramp:'加速中',short:'弧长不足',angle:'转角不足',residual:'偏差过大',invalid:'拟合不稳',straight:'近直线'}
const metres=v=>v.toFixed(3)+' m'
function preview(){
  const {yaw}=tuning
  const speed=/[sad]/.test(key)?Math.min(info.otherMax,tuning.speed):tuning.speed
  $('nominal').textContent=speed?(yaw?metres(speed/yaw):'直行'):(yaw?'原地转向':'静止')
}
function bindTuning(){
  for(const [id,limits] of [['speed',info.linear],['yaw',info.angular]]){
    const field=$(id),slider=$(id+'Range')
    for(const el of [field,slider]){
      el.min=limits[0];el.max=limits.at(-1);el.step='.01';el.value=tuning[id].toFixed(2)
      el.oninput=()=>{
        if(!el.validity.valid||!limits.includes(el.valueAsNumber))return
        tuning[id]=el.valueAsNumber
        if(el===slider)field.value=tuning[id].toFixed(2)
        else slider.value=el.value
        preview()
      }
    }
    field.onblur=()=>{field.value=tuning[id].toFixed(2)}
    field.onkeydown=e=>{if(e.key==='Enter'||e.key==='Escape')field.blur()}
    slider.onpointerup=()=>slider.blur()
  }
  $('arcSummary').onclick=showTurns
  preview()
}
function updateTurns(s){
  const f=s.frame
  const m=f?.turn||f?.turns.at(-1)
  $('arcLabel').textContent=!f?.turn&&m?'上段拟合':'轨迹拟合'
  $('measured').textContent=!m?'—':m.radius!==null?metres(m.radius):!f.turn&&m.reason==='ramp'?'时间不足':reason[m.reason]
  if(!f)return
  for(const segment of [...f.turns,f.turn]){
    if(!segment||segment.end-segment.start<400)continue
    const id=s.generation+'-'+segment.start
    turns.set(id,{...segment,site:s.site,run:s.generation})
    if(turns.size>100)turns.delete(turns.keys().next().value)
  }
}
function showTurns(){
  dialog='turns';release()
  $('dialogTitle').textContent='转弯半径对照'
  const list=[...turns.values()].reverse()
  const rows=list.map(m=>'<tr><td>'+m.site+' · '+(m.start/1000).toFixed(2)+'</td><td>'+num(m.v)+'</td><td>'+num(m.w)+'</td><td>'+num(m.nominal,3)+'</td><td>'+(m.radius===null?'—':num(m.radius,3))+'</td><td>'+(m.rms===null?'—':num(1000*m.rms,1))+'</td></tr>').join('')
  $('detail').innerHTML='<p>指令半径为 |平移速度 / 旋转速度|。拟合半径来自仿真机身的水平轨迹，正转速为左转。误差为轨迹到拟合圆的径向均方根误差。</p>'+
    (rows?'<table><thead><tr><th>场地 · 起始 s</th><th>m/s</th><th>rad/s</th><th>指令 m</th><th>拟合 m</th><th>误差 mm</th></tr></thead><tbody>'+rows+'</tbody></table><button id="exportTurns">导出半径 CSV</button>':'<p>暂无记录。建议从 P44 开始，按住前进左转或右转，保持速度直至拟合值出现。</p>')+
    '<p>打开时的快照。保留本窗口最近 100 段持续至少 0.4 秒的前进或倒车转弯。变速、换向或回零时分段。达到设定速度后再等 0.6 秒，最多使用最近 8 秒。转过至少 30° 且轨迹足够长才显示结果。建议转过 90° 以上再比较。刷新前请先导出。</p>'
  if(rows)$('exportTurns').onclick=()=>{
    const fields=['site','run','start','end','v','w','nominal','radius','rms','arc','samples','reason']
    const lines=['site,run,start_ms,end_ms,v_m_s,w_rad_s,nominal_m,fit_m,radial_rms_m,arc_deg,samples,status',...list.map(m=>fields.map(k=>m[k]).join(','))]
    const a=document.createElement('a')
    a.download='P30W-turns-'+Date.now()+'.csv'
    a.href=URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv'}))
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
  }
  $('dialog').showModal()
}
function bind(){
  $('total').textContent=info.sites.length+' 个布局'
  for(const s of info.sites)$('site').add(new Option(s.site+'  ·  '+s.name,s.site))
  for(const [id,label] of Object.entries(info.cases))$('case').add(new Option(label,id))
  $('rate').innerHTML=info.rates.map(k=>'<button data-rate="'+k+'">'+k+'×</button>').join('')
  $('site').onchange=$('case').onchange=e=>{e.target.blur();reset()}
  bindTuning()
  for(const b of $('mode').children)b.onclick=()=>{if(b.dataset.mode!==sim?.mode)reset(b.dataset.mode)}
  for(const b of $('camera').children)b.onclick=()=>choose(b.dataset.view)
  for(const b of $('rate').children)b.onclick=()=>post('rate',{value:Number(b.dataset.rate)})
  $('play').onclick=play;$('step').onclick=()=>{release(false);post('step')};$('reset').onclick=()=>reset()
  $('map').onclick=()=>choose(view==='follow'?'world':'follow')
  $('plus').onclick=()=>scene.zoom(1.25);$('minus').onclick=()=>scene.zoom(.8);$('center').onclick=()=>choose(view)
  $('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen()
  for(const [k,label] of Object.entries({q:'左转',w:'前进',e:'右转',a:'左移',s:'后退',d:'右移',wq:'前进左转',we:'前进右转'})){
    const b=document.createElement('button');b.dataset.key=k
    b.innerHTML='<kbd>'+k.toUpperCase().split('').join('+')+'</kbd>'+label
    b.onpointerdown=e=>{
      if(e.button!==0)return
      e.preventDefault();b.setPointerCapture(e.pointerId);press(e.pointerId,k)
    }
    b.onpointerup=b.onpointercancel=b.onlostpointercapture=e=>lift(e.pointerId)
    b.oncontextmenu=e=>e.preventDefault()
    $('keys').append(b)
  }
  const keyMap={ArrowUp:'w',ArrowDown:'s',ArrowLeft:'a',ArrowRight:'d'}
  const keyOf=e=>keyMap[e.key]||e.key.toLowerCase()
  window.addEventListener('keydown',e=>{
    if(e.metaKey||e.ctrlKey||e.altKey||$('dialog').open||e.target.tagName==='SELECT'||(e.target.type==='number'&&e.key!==' '))return
    if(e.code==='Space'){
      e.preventDefault();if(!e.repeat)play();return
    }
    const k=keyOf(e)
    if(k.length===1&&'wasdqe'.includes(k)&&sim?.mode==='manual'){
      e.preventDefault();if(!e.repeat)press(e.code||e.key,k)
    }
  })
  window.addEventListener('keyup',e=>lift(e.code||e.key))
  window.addEventListener('blur',()=>{if(sim?.mode==='manual')pauseOnHide()})
  window.addEventListener('pagehide',pauseOnHide)
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseOnHide()})
  $('help').onclick=()=>openDialog('help')
  $('joints').onclick=()=>openDialog('joints')
  $('close').onclick=()=>$('dialog').close()
  $('dialog').onclose=()=>{dialog=''}
  $('readouts').innerHTML=['平面速度','航向角','机身高度'].map((t,i)=>'<div><label>'+t+'</label><b id="val'+i+'">—</b><small>'+['m/s','°','m'][i]+'</small></div>').join('')
}
function openDialog(name){
  dialog=name;release()
  $('dialogTitle').textContent=name==='help'?'操作说明':'16 轴反馈与 MIT 目标'
  if(name==='help'){
    $('detail').innerHTML='<p><b>自动巡检</b>　选择场地与工况后开始。本地规则 Agent 沿金色虚线依次巡检三个点，再返回起点。青色箭头表示机头方向。场景里的低障按工况在途中出现。</p><p><b>手动驾驶</b>　按住 W / S 前进或后退，A / D 左右横移，Q / E 左右旋转。按住 W 加 Q 或 E 可前进左转或右转。松开转向键继续直行，松开 W 继续原地旋转。也可以长按组合按钮或双指操作。S、A、D 也可搭配转向键。相反键互抵，前后优先于横移。全部松开后请求回零。前进最高 1.00 m/s，后退和横移最高 0.35 m/s，旋转最高 0.70 rad/s。前进与旋转可分别拖动滑块或输入数值。指令半径按两项设定值计算。建议选 P44 以 0.25 m/s 和 0.50 rad/s 长按转弯，金线为仿真轨迹，蓝色虚线为拟合圆，点半径栏查看各段数据。碰撞后请重置。</p><p><b>时钟与视角</b>　空格开始或暂停，单步推进 20 ms。倍率是目标值，实际速度取决于本机。拖动旋转、滚轮缩放，右键拖动全景。跟随会隐藏遮挡机身的模型，碰撞边界仍保留。</p><p><b>数据范围</b>　暂停或结束后可点“导出 CSV”保存完整控制步的仿真结果。切换模式、场地或工况会从起点重建，重置会清空当前临时轨迹。边界显示为矮栏，俯视图请以小地图为准。所有反馈均来自本机仿真，未连接真机。仅用一个窗口控制。</p>'
  }else{stamp=-1;table()}
  $('dialog').showModal()
}
const num=(x,d=2)=>Math.abs(x)<.5*10**(-d)?(0).toFixed(d):x.toFixed(d)
function clock(ms){
  const pad=v=>String(Math.floor(v)).padStart(2,'0')
  return pad(ms/60000)+':'+pad(ms/1000%60)+'.'+pad(ms/10%100)
}
function table(){
  const f=sim?.frame
  if(!f){$('detail').textContent='等待仿真数据';return}
  if(f.ms===stamp)return
  stamp=f.ms
  const rows=f.q.map((q,i)=>{
    const pos=['左前','右前','左后','右后'][i%4]+['髋','大腿','小腿','轮'][Math.floor(i/4)]
    return '<tr><td>'+pos+'</td>'+[q,f.v[i],f.mit[i][0],f.mit[i][1]].map(v=>'<td>'+num(v,3)+'</td>').join('')+'</tr>'
  })
  $('detail').innerHTML='<small>仿真时刻 '+clock(f.ms)+'　角度 rad　速度 rad/s</small><table><thead><tr><th>关节</th><th>角度</th><th>速度</th><th>目标角</th><th>目标速度</th></tr></thead><tbody>'+rows.join('')+'</tbody></table><small>MIT 为上一控制步的参考值。腿以角度为主，轮以速度为主。</small>'
}
function plot(f){
  $('roll').textContent=num(f.angles[0])+'°';$('pitch').textContent=num(f.angles[1])+'°'
  if(samples.at(-1)?.[0]!==f.ms)samples.push([f.ms,...f.angles.slice(0,2)])
  while(samples[0][0]<f.ms-8000)samples.shift()
  const canvas=$('trace'),c=canvas.getContext('2d')
  const w=canvas.width=Math.round(canvas.clientWidth*2),h=canvas.height=Math.round(canvas.clientHeight*2)
  const amp=Math.max(1,Math.ceil(Math.max(...samples.flatMap(r=>r.slice(1).map(Math.abs)))))
  c.clearRect(0,0,w,h)
  c.lineWidth=1;c.strokeStyle='#33404c';c.beginPath()
  for(let i=0;i<=4;i++){
    const x=i*(w-56)/4;c.moveTo(x,9);c.lineTo(x,h-9)
    const y=(h-24)*i/4+12;c.moveTo(0,y);c.lineTo(w-56,y)
  }
  c.stroke();c.fillStyle='#98a8b8';c.font='21px monospace';c.textAlign='right'
  for(const i of [-1,0,1])c.fillText(i*amp+'°',w,h/2+7-i*(h/2-12))
  for(let j=1;j<=2;j++){
    c.lineWidth=3;c.strokeStyle=j===1?'#ffc14a':'#63d4ef';c.beginPath()
    let x,y
    for(const r of samples){
      x=(w-56)*(1-(f.ms-r[0])/8000);y=h/2-r[j]/amp*(h/2-12);c.lineTo(x,y)
    }
    c.stroke();c.beginPath();c.fillStyle=c.strokeStyle;c.arc(x,y,5,0,Math.PI*2);c.fill()
  }
}
const reasons={occupied:'发现低障',missing:'侧视缺帧',uncertain:'前方视野不完整',stale:'侧视数据过期',
 contact:'接触边界或障碍',limit:'到达手动时限',error:'仿真异常',no_anchor:'停车待复核'}
function update(s){
  const f=s.frame,auto=s.mode==='auto',status=s.status,changed=selection!==s.generation||sim?.generation!==s.generation
  const paused=status==='paused',running=status==='running',ended=status==='finished'
  const newFrame=changed||sim?.frame?.ms!==f?.ms
  sim=s;selection=s.generation
  connected=true
  lamp('online','仿真已连接','ok')
  if(changed){
    release(false);samples=[];stamp=-1;notice('')
    site=info.sites.find(a=>a.site===s.site)
    $('site').value=s.site;$('case').value=s.case
    $('title').textContent=site.name+(scene.flat?' · 二维':'');$('code').textContent=s.site
    toggle('mode','mode',s.mode)
    $('driver').hidden=auto;$('caseLabel').hidden=!auto
    $('buttons').classList.toggle('manual',!auto)
  }
  if(!auto)updateTurns(s)
  if(ended||status==='error')release(false)
  const wait=status==='loading'
  $('loading').hidden=!wait&&status!=='error'
  if(wait||status==='error')$('loading').textContent=wait?'正在重建仿真场景…':'仿真异常，请重置或切换场地'
  $('play').disabled=!(paused||running||ended)
  $('save').hidden=!(f?.ms>(s.result?.outcome==='contact'?20:0)&&(paused||ended))
  $('save').href='/download/'+s.generation
  $('step').disabled=!paused;$('reset').disabled=wait
  for(const b of document.querySelectorAll('#mode button,select,#rate button,#keys button'))b.disabled=wait
  toggle('rate','rate',s.rate)
  const title=running?'暂停':ended?'回到起点':f?.ms?'继续':auto?'开始巡检':'启动仿真'
  if($('play').textContent!==title)$('play').innerHTML=icon(running?'pause':ended?'reset':'play')+title
  if(!f){
    lamp('runState',wait?'初始化':'异常');$('timer').textContent='—';$('progress').textContent=''
    $('task').textContent=auto?'准备巡检':'准备手动驾驶'
    for(const id of ['val0','val1','val2','roll','pitch'])$(id).textContent='—'
    $('trace').getContext('2d').clearRect(0,0,660,165)
    if(dialog==='joints')table()
    return
  }
  $('timer').textContent=clock(f.ms)
  const done=s.visits.map(v=>v.station),out=s.result?.outcome,success=out==='complete'
  const fault=f.fault||s.result?.reason||out
  const stopped=reasons[fault]
  if(stopped)notice(stopped+(ended?' · 仿真已停止':f.still?' · 已停稳':' · 制动中'),true)
  else if(success)notice('巡检完成，已返回起点',true)
  else if(performance.now()>noticeTime)notice('')
  const t=s.task
  lamp('runState',ended?(success?'已完成':'已结束'):running?'运行中':f.ms?'已暂停':'就绪',ended&&!success?'bad':running||success?'ok':'warn')
  const phase=stopped|| (success?'已返航':!t.station?'返回起点':(t.skill==='inspect'?'检查点位 ':'前往点位 ')+t.station)
  $('task').textContent=auto?phase+'  ·  '+(t.index||0)+' / '+(t.total||'—')+' 步':'手动驾驶  ·  '+(f.still?'静止':'运动中')
  if(auto){
    const items=[['起点','S',f.ms>0?'passed':'now'],...site.order.map(n=>{
      const v=s.visits.find(v=>v.station===n)
      return [v?(v.result==='alarm'?'告警':'正常'):'巡检点',n,v?(v.result==='alarm'?'now':'passed'):t.station===n?'now':'']
    }),['返航','↩',success?'passed':t.station===0?'now':'']]
    const schedule=items.map(([label,n,c])=>'<b class="'+c+'"><em>'+n+'</em>'+label+'</b>').join('<s></s>')
    if($('progress').innerHTML!==schedule)$('progress').innerHTML=schedule
  }else{
    $('progress').textContent='指令　前向 '+num(f.cmd[0])+' m/s　左向 '+num(f.cmd[1])+' m/s　旋转 '+num(f.cmd[2])+' rad/s'
  }
  if(newFrame||ended&&seen!==s.generation){
    if(ended)seen=s.generation
    scene.show(site,f,auto,done)
    map($('map').firstElementChild,site,f,auto,done)
    $('val0').textContent=num(Math.hypot(...f.vel.slice(0,2)))
    $('val1').textContent=num(f.angles[2],1)
    $('val2').textContent=num(f.xyz[2],3)
    plot(f)
    if(dialog==='joints')table()
  }
}
async function poll(){
  try{
    const s=await get('state')
    if(!busy&&s.generation>=selection)update(s)
  }catch(error){console.error(error);offline()}
  setTimeout(poll,sim?.status==='running'?35:115)
}
async function start(){
  info=await get('catalog')
  scene=await create($('space'),info.meshes)
  bind()
  if(scene.flat){
    $('code').textContent='二维视图'
    choose('top');$('mapbox').hidden=true
    for(const b of $('camera').children)b.disabled=b.dataset.view!=='top'
    notice('WebGL 不可用，已切换二维俯视')
  }
  new ResizeObserver(()=>{if(sim?.frame)plot(sim.frame)}).observe($('trace'))
  await poll()
  setInterval(()=>{if(!document.hidden&&sim?.status==='running')post('heartbeat')},580)
}
start().catch(e=>{console.error(e);$('loading').textContent='加载失败，请检查本机仿真服务与网格文件后刷新'})
