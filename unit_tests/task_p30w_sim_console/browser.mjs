/** Check the local interactive UI and the real simulation control connection. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
 paths:[fileURLToPath(new URL('../../../Tools/robodog_lab/web',import.meta.url)),
        home+'/Workspace/RoboDog/Tools/robodog_lab/web',
        home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const b=await chromium.launch({executablePath:home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',args:['--disable-dev-shm-usage','--enable-unsafe-swiftshader','--disable-background-networking','--disable-extensions']})
const page=await b.newPage({viewport:{width:1366,height:820}})
page.on('pageerror',e=>console.log(e))
page.on('console',s=>console.log(s.type(),s.text().slice(0,160)))
page.on('response',r=>{if(r.status()>300)console.log(r.status(),r.url())})
const url='http://127.0.0.1:18765'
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
 if((await read()).mode==='manual')await switchTo('[data-mode="auto"]',s=>s.mode==='auto')
 if((await read()).site!=='P75')await switchTo('#site',s=>s.site==='P75','P75')
 if((await read()).case!=='clear')await switchTo('#case',s=>s.case==='clear','clear')
 await switchTo('#reset',s=>s.frame.ms===0)
 assert.equal(await page.locator('#site option').count(),34)
 assert.equal(await page.locator('#case option').count(),8)
 await snap('控制台');console.log(await layout())
 await page.click('#step')
 await until(s=>s.status==='paused'&&s.frame.ms===20)
 await page.click('[data-rate="4"]')
 await until(s=>s.rate===4)
 await page.click('#play')
 await until(s=>s.status==='running'&&s.frame.ms>=760)
 await page.waitForSelector('#play:text("暂停")')
 await page.keyboard.press('Space')
 const p=await until(s=>s.status==='paused')
 await page.waitForTimeout(250)
 assert.equal((await read()).frame.ms,p.frame.ms)
 await page.waitForSelector('#save:visible')
 const [dl]=await Promise.all([page.waitForEvent('download'),page.click('#save')])
 const csv=readFileSync(await dl.path(),'utf8').trim().split(/\r?\n/)
 const cols=csv[0].split(',')
 assert.equal(cols.length,26+16*2+16*6)
 assert.equal(new Set(cols).size,cols.length)
 for(const line of csv.slice(1))assert.equal(line.split(",").length,cols.length)
 assert.equal(csv.length,p.frame.ms/20+1)
 const row=csv.at(-1).split(',')
 assert.equal(row[cols.indexOf('state_ms')],String(p.frame.ms))
 assert.equal(row[cols.indexOf('cmd_ms')],String(p.frame.ms-20))
 assert.equal(Number(row[cols.indexOf('RR_wheel_dq')]),p.frame.v[15])
 console.log('CSV match',cols.length,'fields',csv.length-1,'ticks')
 await page.click('#joints')
 assert.equal(await page.locator('#detail tbody tr').count(),16)
 await snap('反馈');await page.keyboard.press('Escape')
 await page.click('[data-view="world"]');await snap('路线')
 await page.click('[data-view="top"]');await snap('俯视')
 await page.click('#map')
 await page.click('#plus');await page.click('#minus');await page.click('#center')
 await switchTo('#case',s=>s.case==='common_low','common_low')
 await switchTo('#site',s=>s.site==='P103','P103')
 await switchTo('[data-mode="manual"]',s=>s.mode==='manual')
 console.log('manual',await layout());await snap('驾驶')
 await page.keyboard.down('w')
 const forward=await until(s=>s.frame?.cmd[0]>.02)
 assert.deepEqual(forward.frame.cmd.slice(1),[0,0])
 await page.keyboard.up('w')
 await until(s=>s.frame?.cmd.every(v=>v===0))
 const box=await page.locator('[data-key="a"]').boundingBox()
 await page.mouse.move(box.x+10,box.y+12)
 await page.mouse.down()
 const left=await until(s=>s.frame?.cmd[1]>.02)
 assert.equal(left.frame.cmd[0],0)
 await page.mouse.up()
 await until(s=>s.frame?.cmd.every(v=>v===0))
 await page.keyboard.down('e')
 await until(s=>s.frame?.cmd[2]<0)
 await page.evaluate(()=>window.dispatchEvent(new Event('blur')))
 await page.keyboard.up('e')
 await until(s=>s.status==='paused')
 await switchTo('#reset',s=>s.frame.ms===0)
 await page.setViewportSize({width:390,height:844})
 await snap('手机驾驶');console.log('mobile',await layout())
 await switchTo('[data-mode="auto"]',s=>s.mode==='auto')
 await snap('手机巡检')
 assert.ok((await layout()).bounds[0]<=390)
 await page.setViewportSize({width:1280,height:720})
 await switchTo('#site',s=>s.site==='P75','P75')
 console.log('small',await layout())
 await page.click('#help');await page.click('#close')
 await page.click('[data-view="world"]')
 await switchTo('#case',s=>s.case==='common_low','common_low')
 await page.click('[data-rate="16"]');await until(s=>s.rate===16)
 await page.click('#play')
 const final=await until(s=>s.status==='finished',45000)
 assert.equal(final.result.reason,'occupied')
 await snap('制动')
 await switchTo('#case',s=>s.case==='clear','clear')
 assert.deepEqual(errors,[])
 console.log('BROWSER PASS',final.result.reason,final.result.stop_ms)
}finally{await b.close()}
