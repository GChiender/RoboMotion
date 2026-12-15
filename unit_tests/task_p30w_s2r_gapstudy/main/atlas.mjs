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
assert.ok(html && out,'node atlas.mjs /abs/巡检地图.html /abs/preview')
mkdirSync(out,{recursive:true})
const file=resolve(html), href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try{
 const page=await browser.newPage({offline:true,viewport:{width:1366,height:930}})
 const errors=[];page.on('pageerror',e=>errors.push(e.message))
 await page.goto(href)
 const n=()=>page.locator('button').count()
 const label=()=>page.locator('#title').innerText()
 assert.equal(await n(),32)
 assert.match(await label(),/V730/)
 await page.screenshot({path:join(out,'overview.png'),fullPage:true})
 await page.selectOption('#filter','again');assert.equal(await n(),3)
 await page.selectOption('#filter','all');assert.equal(await n(),532)
 const count=await page.evaluate(()=>{
  let result=0
  for(const b of document.querySelectorAll('button')){
   b.click()
   if(document.querySelector('#title').innerText.includes(b.querySelector('b').innerText)&&document.querySelector('#map circle'))result++
  }
  return result
 })
 assert.equal(count,532)
 await page.fill('#search','F01');assert.match(await label(),/^F01/)
 assert.equal(await page.locator('#result').isVisible(),false)
 await page.fill('#search','nonexistent');assert.equal(await n(),0)
 await page.fill('#search','V702')
 for(const k of ['imuGap','mitGap','rxGap','drive']){
  await page.selectOption('#test',k)
  assert.equal(await page.locator('#chart polyline').count(),1)
 }
 for(const width of [390,320]){
  await page.setViewportSize({width,height:840})
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
  await page.screenshot({path:join(out,width+'.png'),fullPage:true})
 }
 assert.deepEqual(errors,[]);console.log('PASS atlas 532 32 3 4 desktop mobile')
}finally{await browser.close()}
