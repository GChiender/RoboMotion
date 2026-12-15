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
assert.ok(html && out,'node view.mjs /abs/连续时钟.html /abs/preview')
mkdirSync(out,{recursive:true})
const file=resolve(html), href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage']
})
try {
 const page=await browser.newPage({offline:true,viewport:{width:1250,height:1010}})
 const errors=[]
 page.on('pageerror',err=>errors.push(err.message))
 page.on('request',r=>{if (r.url()!==href) errors.push(r.url())})
 page.on('console',m=>{if (m.type()==='error') errors.push(m.text())})
 page.setDefaultTimeout(3500)
 const get=s=>page.locator(s).innerText()
 const click=s=>page.locator(s).click()
 const shot=async name=>{
   await page.evaluate(()=>window.scrollTo(0,0))
   await page.screenshot({path:join(out,name+'.png'),fullPage:true})
 }
 async function checkWidth(){
   const excess=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth)
   assert.ok(excess<=0,'horizontal overflow '+excess)
 }
 for(const [width,name] of [[1250,'桌面'],[390,'手机']]){
   await page.setViewportSize({width,height:width>1000?1010:844})
   await page.goto(href)
   await page.evaluate(()=>document.fonts.ready)
   assert.deepEqual(errors,[])
   await checkWidth()
   assert.equal(await page.locator('#site option').count(),32)
   assert.match(await get('#over'),/0 \/ 32/)
   assert.match(await get('#edge'),/32 \/ 32/)
   assert.match(await get('#fresh'),/32 \/ 32/)
   assert.match(await get('#stops'),/183\.80\s+—\s+待确认/)
   assert.equal(await get('#state'),'已转复核')
   assert.match(await get('#delta'),/2\.0655/)
   assert.match(await get('#diagnosis'),/1\.5247/)
   assert.match(await get('#cams'),/5\.319/)
   assert.match(await get('#old'),/-4\.433/)
   assert.match(await get('#new'),/3\.209/)
   await shot(name)
   await click('#edge')
   assert.match(await get('#stops'),/183\.80\s+185\.20\s+已确认/)
   await click('#limit')
   assert.match(await get('#stops'),/待确认/)
   await click('#over')
   assert.equal(await get('#state'),'已转复核')
   await click('#shot')
   assert.doesNotMatch(await get('#state'),/复核/)
   await click('#begin')
   assert.equal(await get('#outcome'),'当前已确认 0 / 3 站')
   await click('#fresh')
   await click('#end')
   assert.equal(await get('#state'),'已返航')
   const count=await page.evaluate(()=>{
     const id=k=>document.getElementById(k)
     const payload=JSON.parse(id('payload').textContent)
     let n=0
     for(const [k,room] of Object.entries(payload.sites)){
       id('site').value=k
       id('site').dispatchEvent(new Event('change'))
       for(const [tag,run] of Object.entries(room.runs)){
         id(tag).click()
         id('end').click()
         const t=Number(id('time').value)
         const x=Number(id('robot').getAttribute('cx')),y=Number(id('robot').getAttribute('cy'))
         const [ex,ey]=run.route.at(-1)
         const confirmed=[...id('stops').rows].filter(r=>r.lastChild.textContent==='已确认').length
         if(Math.abs(x-ex)>1e-5 || Math.abs(y+ey-room.geom.size[1])>1e-5 || t!==run.end ||
           confirmed!==run.events.filter(([,ack])=>ack!==null).length ||
           (id('state').textContent==='已返航')!==run.done || document.documentElement.scrollWidth>window.innerWidth){
           throw new Error('route mismatch '+k+' '+tag)
         }
         n++
       }
     }
     return n
   })
   assert.equal(count,96)
   const nq=await page.locator('#queue button').count()
   assert.ok(nq===2||nq===3)
   for(let k=0;k<nq;k++){
     await click('#q'+k)
     const s=await page.evaluate(k=>JSON.parse(document.getElementById('payload').textContent).queues[k].result,k)
     assert.equal(await get('#qstate'),s.fault_ms===null?'队列已完成':'转人工复核')
     assert.equal(await page.locator('#qsteps tr').count(),s.maps)
     assert.doesNotMatch(await get('#qresult'),/null|NaN|undefined/)
     if(k===0)assert.match(await get('#qresult'),/539\.46.*图像超期/)
     if(k===1)assert.match(await get('#qresult'),/540\.28.*耗尽/)
   }
   await click('#margins')
   assert.notEqual(await page.locator('#sample').inputValue(),'8062')
   await page.locator('#sample').press('Home')
   assert.match(await get('#pair'),/序号 7 /)
   await click('#tight')
   assert.match(await get('#pair'),/序号 8069 /)
   assert.match(await get('#latency'),/70\.661.*63\.019/)
   await click('#reverse')
   assert.match(await get('#diagnosis'),/2\.6425/)
   await click('#angle')
   assert.notEqual(await page.locator('#frame').inputValue(),'80')
   await page.locator('#frame').press('Home')
   assert.match(await get('#readout'),/0\.000/)
   await click('#last')
   await click('#align')
   assert.match(await get('#diagnosis'),/1\.5247/)
   await checkWidth()
   assert.deepEqual(errors,[])
   console.log(JSON.stringify({width,maps:32,runs:count,queues:nq,external:0,errors:0}))
 }
} finally {
 await browser.close()
}
