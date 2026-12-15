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
assert.ok(html && out,'node view.mjs /abs/巡检节奏.html /abs/preview')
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
 await page.click('#high')
 assert.match(await get('#visits'),/确认 2 站.*仅拍照 1 站/)
 await page.screenshot({path:join(out,'宽屏.png'),fullPage:true})
 await page.selectOption('#site','V702')
 assert.match(await get('#visits'),/确认 3 站/)
 await page.locator('#time').evaluate(s=>{s.value=125000;s.dispatchEvent(new Event('input'))})
 assert.match(await get('#now'),/^125.00/)
 assert.match(await get('#aligned'),/^296 /)
 await page.selectOption('#lane','1')
 assert.match(await get('#aligned'),/^0 /)
 await page.locator('#offset').evaluate(s=>{s.value=575;s.dispatchEvent(new Event('input'))})
 assert.match(await get('#count'),/偏移 575/)
 await page.setViewportSize({width:365,height:810})
 for(const group of ['high','half','v10']){
   await page.click('#'+group)
   for(let i=701;i<=732;i++){
     await page.selectOption('#site','V'+i)
     assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth && document.querySelectorAll('#map polyline').length===2))
   }
 }
 await page.screenshot({path:join(out,'窄屏.png'),fullPage:true})
 assert.deepEqual(errors,[])
 console.log('PASS 96 routes, 32 sites, 2 lanes, 2 viewports')
}finally{await browser.close()}
