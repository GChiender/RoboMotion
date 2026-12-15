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
assert.ok(html && out,'node view.mjs /abs/巡检时限.html /abs/preview')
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
 assert.equal(await get('#ready'),'200 ms')
 assert.equal(await get('#first'),'0.140 s')
 assert.match(await get('#fail'),/^5293 /)
 assert.equal(await page.locator('#site option').count(),32)
 assert.equal(await page.locator('#mode option').count(),10)
 await page.screenshot({path:join(out,'历史.png'),fullPage:true})
 await page.selectOption('#mode','prior20')
 assert.equal(await get('#share'),'61.50%')
 await page.locator('#phase').evaluate(s=>{s.value=14000;s.dispatchEvent(new Event('input'))})
 assert.match(await get('#fail'),/^1 /)
 await page.click('#compare')
 assert.match(await get('#fail'),/^0 /)
 assert.equal(await get('#ready'),'120 ms')
 assert.equal(await get('#margin'),'5.005 ms')
 await page.screenshot({path:join(out,'目标.png'),fullPage:true})
 await page.setViewportSize({width:365,height:768})
 for(let i=701;i<=732;i++){
  await page.selectOption('#site','V'+i)
  assert.equal(await get('#visits'),'3 / 3')
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 }
 await page.selectOption('#site','V721')
 assert.match(await get('#meta'),/仅作物理对照/)
 await page.screenshot({path:join(out,'窄屏.png'),fullPage:true})
 for(const key of await page.locator('#mode option').evaluateAll(els=>els.map(e=>e.value))){
  await page.selectOption('#mode',key)
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 }
 assert.deepEqual(errors,[])
 console.log('PASS 10 profiles, 32 sites, phase 14 ms, two viewports, offline')
}finally{await browser.close()}
