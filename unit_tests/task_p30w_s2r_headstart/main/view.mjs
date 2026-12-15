import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { mkdirSync } from 'node:fs'
import { resolve, join } from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
  paths:[new URL('../../../Tools/robodog_lab/web',import.meta.url).pathname,
         home+'/Workspace/RoboDog/Tools/robodog_lab/web',
         home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out]=process.argv.slice(2)
assert.ok(html && out,'node view.mjs /abs/先到计算.html /abs/preview')
mkdirSync(out,{recursive:true})
const file=resolve(html), href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try{
 const page=await browser.newPage({offline:true,viewport:{width:1250,height:1070}})
 const errors=[]
 page.on('pageerror',err=>errors.push(err.message))
 page.on('request',r=>{if (r.url()!=href) errors.push(r.url())})
 await page.goto(href)
 const get=s=>page.locator(s).innerText()
 assert.match(await get('#selected'),/7 张地图.*7 种类型/)
 assert.match(await get('#visits'),/确认 [0-3] 站/)
 await page.screenshot({path:join(out,'宽屏.png'),fullPage:true})
 const drag=(sel,val)=>page.locator(sel).evaluate((s,v)=>{s.value=v;s.dispatchEvent(new Event('input'))},val)
 assert.match(await get('#span'),/48.33 分钟.*V703.*127.26 秒/)
 await drag('#minutes',8)
 assert.match(await get('#span'),/整段计时仍需复核/)
 await drag('#minutes',300)
 assert.match(await get('#selected'),/28 张地图.*8 种类型/)
 await drag('#minutes',1)
 assert.match(await get('#selected'),/0 张地图/)
 await drag('#minutes',60)
 await page.click('#slots button:nth-child(2)')
 assert.equal(await page.locator('#site').inputValue(),'V703')
 await page.selectOption('#site','V702')
 await drag('#time',125000)
 assert.match(await get('#now'),/^125.00/)
 await page.selectOption('#motion','C14')
 assert.match(await get('#result'),/实测 -1.96/)
 await page.selectOption('#lead','flat')
 assert.match(await get('#result'),/水平两方向/)
 await page.click("#spots button:nth-child(5)")
 assert.match(await get("#when"),/传输样本 D1641/)
 assert.match(await get("#phase"),/个相位超期/)
 await page.click('#spots button:nth-child(3)')
 assert.match(await get('#when'),/传输样本 D2775/)
 await page.selectOption('#tape','old')
 await page.click('#spots button:nth-child(4)')
 assert.match(await get('#reading'),/超期/)
 await page.click('#stall')
 assert.match(await get('#state'),/超期|异常|返航/)
 await drag('#cursor',8073)
 await page.click("#compare")
 assert.match(await get("#outcome"),/45[.]/)
 await page.click("#ahead")
 assert.match(await get("#outcome"),/触发于|归位误差/)
 assert.match(await get('#reading'),/第 8074 对/)
 for(const size of [{width:1250,height:1070},{width:390,height:850}]){
   await page.setViewportSize(size)
   for(const group of ['ahead','stall']){
     await page.click('#'+group)
     for(let i=701;i<=732;i++){
       await page.selectOption('#site','V'+i)
       assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth && document.querySelectorAll('#map polyline').length===2))
     }
   }
 }
 await page.screenshot({path:join(out,'窄屏.png'),fullPage:true})
 assert.deepEqual(errors,[])
 console.log('PASS 64 routes, 32 sites, 2 viewports, budget and queue controls')
}finally{await browser.close()}
