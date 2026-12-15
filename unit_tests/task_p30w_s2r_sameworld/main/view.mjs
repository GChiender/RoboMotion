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
assert.ok(html && out,'node view.mjs /abs/同图接续.html /abs/preview')
mkdirSync(out,{recursive:true})
const file=resolve(html), href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage']
})
try{
 for(const [width,height] of [[1280,990],[390,844]]){
  const page=await browser.newPage({offline:true,viewport:{width,height}}),errors=[]
  page.on('pageerror',error=>errors.push(error.message))
  page.on('request',r=>{if(!r.url().startsWith('file:')&&!r.url().startsWith('data:'))errors.push(r.url())})
  await page.goto(href)
  const cards=await page.locator('#cards button').count()
  assert.equal(cards,32)
  assert.equal(await page.locator('#photos img').count(),6)
  assert.equal(await page.locator('#site').inputValue(),'V702')
  assert.match(await page.innerText('#status'),/两单均已返航/)
  await page.screenshot({path:join(out,'巡检'+width+'.png')})
  let visited=0
  for(const key of await page.locator('#site option').evaluateAll(items=>items.map(x=>x.value))){
    await page.selectOption('#site',key)
    assert.ok((await page.innerText('#title')).includes(key))
    for(const arm of await page.locator('#arm option').evaluateAll(nodes=>nodes.map(x=>x.value))){
      if(arm!=='normal')await page.selectOption('#arm',arm)
      const state=await page.evaluate(()=>{
       const p=JSON.parse(document.getElementById('payload').textContent).find(x=>x.site===document.getElementById('site').value&&x.arm===document.getElementById('arm').value)
       return [p.end_ms,p.captures,p.stations,p.fault_ms,document.documentElement.scrollWidth]
      })
      assert.equal(await page.locator('#slider').inputValue(),state[0])
      assert.equal(await page.locator('#photos img').count(),+state[1])
      assert.equal(await page.locator('#photos .good').count(),+state[2])
      assert.ok(state[4]<=width)
      await page.locator('#photos button').first().evaluate(a=>a.click())
      assert.ok(+await page.locator('#slider').inputValue()<+state[0])
      if(state[3]){
       await page.locator('#events button').filter({hasText:'触发保护'}).evaluate(b=>b.click())
       assert.equal(await page.locator('#slider').inputValue(),state[3])
      }
      visited++
    }
  }
  await page.locator('#cards button[data-site="V708"]').evaluate(b=>b.click())
  assert.match(await page.innerText('#status'),/图像超期/)
  await page.locator('#slider').press('Home')
  assert.equal(await page.locator('#slider').inputValue(),'0')
  assert.equal(visited,36);assert.deepEqual(errors,[])
  console.log(JSON.stringify({width,visited,errors}))
  await page.close()
 }
}finally{await browser.close()}
