/** Offline interaction checks. Pass --draft for an incomplete matrix while the simulator runs. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {mkdirSync} from 'node:fs'
import {resolve,join} from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
  paths:[fileURLToPath(new URL('../../../Tools/robodog_lab/web',import.meta.url)),
         home+'/Workspace/RoboDog/Tools/robodog_lab/web',
         home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out,option]=process.argv.slice(2)
assert.ok(html && out,'node view.mjs /abs/长程返航.html /abs/preview')
const draft=option==='--draft'
mkdirSync(out,{recursive:true})
const href=pathToFileURL(resolve(html)).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage','--disable-extensions']
})
try{
 for(const [width,height] of [[1280,990],[390,844]]){
  const page=await browser.newPage({offline:true,viewport:{width,height},reducedMotion:'reduce'})
  page.setDefaultTimeout(4000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(r.url()!==href&&!r.url().startsWith('data:'))errors.push('unexpected request')})
  await page.goto(href)
  const sites=await page.locator('#site option').evaluateAll(rows=>rows.map(r=>r.value))
  assert.equal(sites.length,await page.locator('#sites button').count())
  if(!draft)assert.equal(sites.length,32)
  assert.ok(sites.includes('V708')&&sites.includes('V702'))
  await page.screenshot({path:join(out,'巡检'+width+'.png')})
  const expected=await page.evaluate(()=>{
   const data=JSON.parse(document.getElementById('payload').textContent)
   const full=data.scenes.filter(r=>r.arm==='full')
   return {full:full.length,clock:data.clock.length,
     old:full.filter(r=>r.old_complete===2).length,complete:full.filter(r=>r.complete===2&&r.stations===6).length,
     late:full.filter(r=>r.outcome==='image_deadline').length,deferred:full.filter(r=>r.outcome==='deferred').length}
  })
  if(!draft){
   assert.equal(expected.full,32)
   const readings=await page.locator('#summary strong').allInnerTexts()
   assert.deepEqual(readings,[expected.old+' / '+expected.full,expected.complete+' / '+expected.full,
       String(expected.late),String(expected.deferred)])
  }
  assert.equal(await page.locator('#clock tbody tr').count(),expected.clock)
  let visited=0,orders=0
  for(const site of sites){
   await page.selectOption('#site',site)
   const arms=await page.locator('#arms button').evaluateAll(rows=>rows.map(r=>r.dataset.arm))
   if(!draft)assert.ok(arms.includes('full'))
   for(const arm of arms){
    await page.locator('#arms button[data-arm="'+arm+'"]').evaluate(b=>b.click())
    const state=await page.evaluate(()=>{
     const record=JSON.parse(document.getElementById('payload').textContent).scenes.find(
       r=>r.site===document.querySelector('#site').value&&r.arm===document.querySelector('#arms [aria-pressed=true]').dataset.arm)
     return [record.end_ms,record.jobs.length,record.stops.length,record.fault_ms,record.outcome,
             document.documentElement.scrollWidth,record.dispatch,record.slack_ms,record.horizon_ms,
             record.axes.length,record.old_end_ms]
    })
    assert.ok((await page.innerText('#focusTitle')).includes(site))
    assert.equal(await page.locator('#slider').inputValue(),String(state[0]))
    assert.equal(await page.locator('#stations button').count(),state[2])
    assert.ok(state[5]<=width,'page width at '+site+' '+arm+' = '+state[5])
    assert.equal(await page.locator('#jobs button').count(),state[1])
    assert.equal(state[9],state[1]*16)
    if(state[7]!=null)assert.ok((await page.innerText('#budget')).includes((state[7]/1000).toFixed(1)))
    const diff=await page.evaluate(()=>{
     const bar=document.getElementById('cursor').getBoundingClientRect()
     const scrub=document.getElementById('slider').getBoundingClientRect()
     return Math.abs(bar.left+bar.width/2-(scrub.right-7))
    })
    assert.ok(diff<=1,'scrubber and time marker must agree')
    if(state[4]==='deferred')assert.match(await page.innerText('#outcome'),/暂缓/)
    if(state[4]==='complete')assert.match(await page.innerText('#outcome'),/两轮返航/)
    if(state[4]==='image_deadline')assert.match(await page.innerText('#outcome'),/图像超期/)
    if(state[3]!=null){
     await page.locator('#fault').evaluate(b=>b.click())
     assert.equal(await page.locator('#slider').inputValue(),String(state[3]))
    }
    if(state[2]){
     const stop=page.locator('#stations button').first()
     await stop.evaluate(b=>b.click())
     assert.equal(await page.locator('#slider').inputValue(),await stop.getAttribute('data-time'))
    }
    for(let j=1;j<=state[1];j++){
     await page.locator('#jobs button[data-job="'+j+'"]').evaluate(b=>b.click())
     assert.equal(await page.locator('#shafts button').count(),16)
     const b=page.locator('#shafts button').last()
     await b.evaluate(x=>x.click())
     assert.ok((await page.innerText('#detail')).includes(await b.getAttribute('data-axis')))
     orders++
    }
    visited++
   }
  }
  assert.equal(await page.locator('#controls button').count(),draft?2:3)
  if(!draft){
   assert.equal(await page.locator('#controls button[data-arm=legacy]').count(),2)
   assert.equal(await page.locator('#controls button[data-site=V708][data-arm=cut]').count(),1)
  }
  for(const b of await page.locator('#controls button').all()){
   const [key,arm]=await b.evaluate(x=>[x.dataset.site,x.dataset.arm])
   await b.evaluate(x=>x.click())
   assert.equal(await page.locator('#site').inputValue(),key)
   assert.equal(await page.locator('#arms [aria-pressed=true]').getAttribute('data-arm'),arm)
  }
  await page.locator('#sites button[data-site=V708]').evaluate(b=>b.click())
  await page.locator('#arms button[data-arm=legacy]').evaluate(b=>b.click())
  await page.locator('#slider').press('Home')
  assert.equal(await page.locator('#slider').inputValue(),'0')
  await page.locator('#slider').press('End')
  assert.equal(await page.locator('#slider').inputValue(),await page.locator('#slider').getAttribute('max'))
  await page.locator('#player').click()
  await page.waitForFunction(()=>{
   const slider=document.getElementById('slider')
   return Number(slider.value)>0 && Number(slider.value)<Number(slider.max)
  })
  await page.locator('#player').click()
  assert.equal(await page.innerText('#player'),'回放时钟')
  await page.locator('#jumpHome').click()
  assert.equal(await page.locator('#slider').inputValue(),await page.locator('#jumpHome').getAttribute('data-time'))
  await page.locator('#metric').selectOption('end_speed')
  assert.equal(await page.locator('#shafts button').count(),16)
  if(!draft)assert.equal(visited,35)
  assert.deepEqual(errors,[])
  console.log(JSON.stringify({width,sites:sites.length,visited,orders,errors}))
  await page.close()
 }
}finally{await browser.close()}
