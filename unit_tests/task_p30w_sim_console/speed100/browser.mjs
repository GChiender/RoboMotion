/** Check the local interactive UI and the real simulation control connection. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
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
 for(const field of ['speed','speedRange'])assert.equal(await page.getAttribute('#'+field,'max'),'1')
 await tune('speed',1)
 assert.equal(await value('yaw'),.5)
 assert.equal(await getText('nominal'),'2.000 m')
 await tune('yaw',.4);assert.equal(await value('speed'),1)
 await knob('speed',.92);assert.equal(await value('yaw'),.4)
 await knob('speed',1);await tune('yaw',.5)
 assert.equal(await value('speed'),1)
 await snap('最高前进速度')
 await page.keyboard.down('w');await page.keyboard.down('q')
 const turn=await until(s=>s.frame?.cmd[0]===1&&s.frame.cmd[2]===.5)
 assert.equal(turn.frame.turn.nominal,2)
 assert.equal(turn.frame.cmd[1],0)
 await until(s=>s.frame.ms>2000)
 await page.keyboard.up('q')
 await until(s=>s.frame.cmd[0]===1&&s.frame.cmd[2]===0)
 await page.keyboard.up('w')
 await until(s=>s.frame.cmd.every(x=>x===0))
 await page.waitForSelector('#play:text("暂停")')
 await page.click('#play')
 await until(s=>s.status==='paused')
 const [dl]=await Promise.all([page.waitForEvent('download'),page.click('#save')])
 const file=readFileSync(await dl.path(),'utf8')
 const rows=file.trim().split(/\r?\n/).slice(1).map(x=>x.split(','))
 assert(rows.some(r=>r[9]==='1'&&Number(r[6])===1&&Number(r[8])===.5))
 assert(rows.every(r=>r.length===154))
 writeFileSync(join(process.argv[2],'1ms.csv'),file)
 console.log('forward 1.00, independent yaw .50, CSV PASS',rows.length)
 await switchTo('#reset',s=>s.frame.ms===0)
 for(const [k,j,v] of [['a',1,.35],['s',0,-.35]]){
  await page.keyboard.down(k)
  await until(s=>s.frame.cmd[j]===v)
  await page.waitForTimeout(270)
  assert.equal((await read()).frame.cmd[j],v)
  await page.keyboard.up(k)
  await until(s=>s.frame.cmd.every(x=>x===0))
 }
 await page.setViewportSize({width:390,height:844})
 await snap('窄屏')
 assert.ok((await layout()).bounds[0]<=390)
 assert.deepEqual(errors,[])
 console.log('SPEED PASS')
}finally{await b.close()}
