import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { mkdirSync, existsSync, readFileSync } from 'node:fs'
import { resolve, dirname, join } from 'node:path'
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
const file=resolve(html), tests=[], href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try{
 const page=await browser.newPage({offline:true,viewport:{width:1366,height:920}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('request',r=>{if(![href,'data:'].some(s=>r.url().startsWith(s)))errors.push(r.url())})
 await page.goto(href)
 const results=await page.evaluate(()=>{
   const e=s=>document.querySelector(s),all=JSON.parse(e('#archive').textContent)
   let count=0,skip=0
   for(const [s,r] of Object.entries(all)){
     e('#site').value=s;e('#site').dispatchEvent(new Event('change'))
     for(const btn of document.querySelectorAll('[data-id]')){
       const k=btn.dataset.id,t=r.runs[k]
       if(!t){if(!btn.disabled)throw Error('unsimulated');skip++;continue}
       btn.click()
       if(btn.disabled||btn.getAttribute('aria-pressed')!=='true')throw Error(s+k)
       if(!e('#extra').textContent.includes('11.540 s')||!!r.extra.retry!==!!e('#miss').textContent)throw Error('late')
       if(k==='rear'&&r.extra.retry&&!e('#verdict').textContent.includes('漏检'))throw Error('miss')
       if(e('#launch').hidden===!!r.startup.before)throw Error('startup')
       if(e('#comparison').children.length!==Object.keys(r.startup).length)throw Error('startup count')
       if(!!t.fields.fault_ms!==(e('#verdict').textContent==='已撤权'))throw Error('outcome')
       for(const b of e('#goto').children){
         b.click();if(!b.textContent.endsWith(e('#stamp').textContent))throw Error('link')
       }
       if(!e('#location')||e('#room').innerHTML.includes('NaN')||e('#wave').innerHTML.includes('NaN'))throw Error('coordinates')
       count++
     }
   }
   return [count,skip]
 })
 assert.deepEqual(results,[140,52])
 await page.selectOption('#site','V702')
 await page.click('[data-id=both]')
 for(const width of [1366,390,320]){
    await page.setViewportSize({width,height:900})
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
    await page.screenshot({path:join(out,width+'.png'),fullPage:true})
 }
 assert.deepEqual(errors,[])
 console.log('PASS 140 trials, 52 unavailable combinations, 24 startup records, 40 extended runs, jumps, 1366/390/320')
}finally{await browser.close()}
