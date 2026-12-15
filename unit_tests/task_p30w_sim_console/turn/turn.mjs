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
const page=await b.newPage({hasTouch:true,viewport:{width:1366,height:820}})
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
 if((await read()).mode!=='manual')await switchTo('[data-mode="manual"]',s=>s.mode==='manual')
 else await switchTo('#reset',s=>s.frame.ms===0)
 const down=k=>page.keyboard.down(k), up=k=>page.keyboard.up(k)
 const cmd=async(x,z,y=0)=>{
   const expected=[x,y,z]
   const at=await until(s=>s.frame?.cmd.every((v,i)=>Math.abs(v-expected[i])<1e-6),3200)
   console.log(at.frame.ms,at.frame.cmd,at.frame.angles[2])
   return at.frame
 }
 const point=async k=>{
   const p=await page.locator('[data-key="'+k+'"]').boundingBox()
   return {x:p.x+p.width/2,y:p.y+p.height/2}
 }
 await down('w');await cmd(.25,0)
 await down('q');const start=await cmd(.25,.5)
 await until(s=>s.frame.ms>start.ms+1050)
 await up('q');const follow=await cmd(.25,0)
 assert.ok(follow.angles[2]>start.angles[2]+8)
 assert.ok(Math.hypot(...follow.xyz.slice(0,2).map((v,i)=>v-start.xyz[i]))>.08)
 await down('e');await cmd(.25,-.5)
 await up('w');await cmd(0,-.5)
 await up('e');await cmd(0,0)
 await down('q');await down('w');await cmd(.25,.5)
 await down('e');await cmd(.25,0)
 await up('q');await cmd(.25,-.5)
 await up('e');await up('w');await cmd(0,0)
 await down('w');await down('ArrowUp');await up('w');await cmd(.25,0)
 const p=await point('q')
 await page.mouse.move(p.x,p.y);await page.mouse.down();await cmd(.25,.5)
 await page.mouse.up();await cmd(.25,0);await up('ArrowUp');await cmd(0,0)
 await switchTo('#reset',s=>s.frame.ms===0)
 for(const k of ['wq','we']){
   const p=await point(k)
   await page.mouse.move(p.x,p.y);await page.mouse.down();await cmd(.25,k==='wq'?.5:-.5)
   if(k==='wq')await snap('左转')
   await page.mouse.up();await cmd(0,0)
 }
 await page.keyboard.press('Space')
 const final=await until(s=>s.status==='paused')
 await page.waitForSelector('#save:visible')
 const [dl]=await Promise.all([page.waitForEvent('download'),page.click('#save')])
 const csv=readFileSync(await dl.path(),'utf8').trim().split(/\r?\n/).slice(1).map(row=>row.split(',').slice(6,12).map(Number))
 for(const z of [.5,-.5])assert(csv.some(r=>r[0]===.25&&r[1]===0&&r[2]===z&&r[3]===.25&&r[4]===0&&r[5]===z))
 console.log('CSV PASS',csv.length)
 await page.setViewportSize({width:1280,height:720})
 await switchTo('#reset',s=>s.frame.ms===0)
 console.log('small',await layout())
 await page.setViewportSize({width:390,height:844})
 const dev=await page.context().newCDPSession(page)
 const touch=(type,...touchPoints)=>dev.send('Input.dispatchTouchEvent',{type,touchPoints})
 const a={...await point('w'),id:1},c={...await point('e'),id:2}
 await touch('touchStart',a);await cmd(.25,0)
 await touch('touchStart',a,c);await cmd(.25,-.5)
 await snap('双指右转')
 await touch('touchCancel');await cmd(0,0)
 console.log('mobile',await layout())
 assert.ok((await layout()).bounds[0]<=390)
 await down('w');await down('q');await cmd(.25,.5)
 await page.evaluate(()=>window.dispatchEvent(new Event('blur')))
 await until(s=>s.status==='paused')
 await up('w');await up('q')
 await page.waitForSelector('#play:text("继续")')
 await page.keyboard.press('Space');await cmd(0,0)
 await switchTo('#reset',s=>s.frame.ms===0)
 assert.deepEqual(errors,[])
 console.log('TURN PASS')
}finally{await b.close()}
