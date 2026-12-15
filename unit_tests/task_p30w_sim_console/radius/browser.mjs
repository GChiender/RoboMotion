/** Check the local interactive UI and the real simulation control connection. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
 paths:[fileURLToPath(new URL('../../../../Tools/robodog_lab/web',import.meta.url)),
        home+'/Workspace/RoboDog/Tools/robodog_lab/web',
        home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const b=await chromium.launch({executablePath:home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',args:['--disable-dev-shm-usage','--enable-unsafe-swiftshader','--disable-background-networking','--disable-extensions']})
const page=await b.newPage({hasTouch:true,viewport:{width:1366,height:850}})
page.on('pageerror',e=>console.log(e))
page.on('console',s=>console.log(s.type(),s.text().slice(0,160)))
page.on('response',r=>{if(r.status()>300)console.log(r.status(),r.url())})
const url='http://127.0.0.1:18766'
async function snap(name){
 await page.waitForTimeout(650)
 await page.screenshot({path:join(process.argv[2],name+'.png'),fullPage:true})
}
const errors=[]
page.on('pageerror',e=>errors.push(String(e)))
const read=async()=>await (await page.request.get(url+'/state')).json()
async function until(fn,timeout=11000){
 const end=Date.now()+timeout
 let s
 while(Date.now()<end){
   s=await read()
   if(fn(s))return s
   await page.waitForTimeout(60)
 }
 throw Error('timeout '+JSON.stringify(s).slice(0,210))
}
async function ready(){
 await page.waitForFunction(()=>document.querySelector('#loading').hidden&&!document.querySelector('#play').disabled)
}
async function switchTo(selector,fn,select){
 const {generation}=await read()
 if(select)await page.selectOption(selector,select)
 else await page.click(selector)
 await until(s=>s.generation>generation&&s.status==='paused'&&fn(s))
 await page.waitForTimeout(220)
 await ready()
}
const layout=()=>page.evaluate(()=>({
 screen:[innerWidth,innerHeight],bounds:[document.body.scrollWidth,document.body.scrollHeight],
 panel:document.querySelector('aside').scrollHeight-document.querySelector('aside').clientHeight,
 canvas:document.querySelector('#space canvas').width,trace:document.querySelector('#trace').getBoundingClientRect().height
}))
try{
 await page.goto(url);await ready()
 if((await read()).mode!=='manual')await switchTo('[data-mode="manual"]',s=>s.mode==='manual')
 if((await read()).site!=='P44')await switchTo('#site',s=>s.site==='P44','P44')
 await switchTo('#reset',s=>s.frame.ms===0)
 const tune=async (name,n)=>{
   await page.fill('#'+name,String(n))
   await page.locator('#'+name).press('Enter')
   assert.equal(Number(await page.inputValue('#'+name+'Range')),n)
 }
 const value=async(id)=>Number(await page.inputValue('#'+id))
 const knob=async(name,n)=>page.locator('#'+name+'Range').evaluate((el,v)=>{
   el.value=String(v);el.dispatchEvent(new Event('input',{bubbles:true}))
 },n)
 const getText=async id=>page.locator('#'+id).textContent()
 await tune('speed',.21)
 assert.equal(await value('yaw'),.5)
 await tune('yaw',.35);assert.equal(await getText('nominal'),'0.600 m')
 await knob('speed',0);assert.equal(await getText('nominal'),'原地转向')
 await knob('yaw',0);assert.equal(await getText('nominal'),'静止')
 await knob('speed',.25);assert.equal(await getText('nominal'),'直行')
 await tune('yaw',.3);assert.equal(await getText('nominal'),'0.833 m')
 await snap('起点');console.log('desktop',await layout())
 await page.keyboard.down('w');await page.keyboard.down('q')
 const first=await until(s=>s.frame.turn?.radius>0,12000)
 await until(s=>s.frame.turn?.samples>=190,12000)
 const start=(await read()).frame.turn
 console.log('first turn',start)
 assert.equal(start.v,.25);assert.equal(start.w,.30);assert.ok(start.arc>=30)
 await snap('试跑')
 await knob('yaw',.5)
 const change=await until(s=>s.frame.turn?.w===.50&&s.frame.cmd[2]===.5)
 assert.equal(change.frame.turn.v,.25)
 assert.equal(change.frame.cmd[0],.25)
 assert.equal(change.frame.turns.at(-1).w,.3)
 assert.equal(change.frame.turn.radius,null)
 await until(s=>s.frame.turn?.samples>=140)
 await knob('speed',.17)
 const last=await until(s=>s.frame.turn?.v===.17&&s.frame.cmd[0]===.17)
 assert.equal(last.frame.turn.w,.5)
 assert.equal(last.frame.cmd[2],.5)
 await until(s=>s.frame.turn?.samples>=140)
 await page.keyboard.up('q');await page.keyboard.up('w')
 await until(s=>s.frame.cmd.every(x=>x===0)&&s.frame.turns.length>=3)
 await page.waitForSelector('#play:text("暂停")')
 await page.keyboard.press('Space');await until(s=>s.status==='paused')
 await page.waitForSelector('#play:text("继续")')
 const result=await read()
 console.log('records',result.frame.turns)
 assert.ok(result.frame.turns.every(t=>t.radius>0&&t.rms>=0))
 const download=async id=>{
   const [dl]=await Promise.all([page.waitForEvent('download'),page.click('#'+id)])
   return readFileSync(await dl.path(),'utf8').trim().split(/\r?\n/).map(row=>row.split(','))
 }
 const csv=await download('save')
 assert.equal(csv[0].length,154)
 for(const t of result.frame.turns){
   const rows=csv.slice(1).filter(row=>Number(row[3])>=t.start&&Number(row[4])<=t.end)
   assert.equal(rows.length,(t.end-t.start)/20)
   for(const row of rows)assert.deepEqual(row.slice(9,12).map(Number),[t.v,0,t.w])
 }
 await page.click('#arcSummary')
 const history=await download('exportTurns')
 assert.equal(history.length,4)
 for(const [i,entry] of history.slice(1).reverse().entries()){
   assert.equal(Number(entry[7]),result.frame.turns[i].radius)
 }
 await snap('对照表');await page.click('#close')
 await page.setViewportSize({width:1280,height:720})
 await snap('小屏');console.log('small',await layout())
 await switchTo('#reset',s=>s.frame.ms===0)
 await page.setViewportSize({width:390,height:844})
 await snap('手机');console.log('phone',await layout())
 assert.ok((await layout()).bounds[0]<=390)
 await page.click('#arcSummary')
 assert.equal(await page.locator('#detail tbody tr').count(),3)
 await page.click('#close')
 await tune('yaw',.7);await tune('speed',.1)
 await page.keyboard.down('e')
 await until(s=>s.frame.cmd[2]===-.70&&s.frame.cmd[0]===0)
 await page.keyboard.up('e')
 await until(s=>s.frame.cmd.every(x=>x===0))
 assert.deepEqual(errors,[])
 console.log('RADIUS PASS')
}finally{await b.close()}
