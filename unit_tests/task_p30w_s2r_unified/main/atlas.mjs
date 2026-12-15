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
 const page=await browser.newPage({offline:true,viewport:{width:1366,height:920}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('request',r=>{if(![href,'data:'].some(s=>r.url().startsWith(s)))errors.push(r.url())})
 await page.goto(href)
 const results=await page.evaluate(()=>{
   const e=id=>document.getElementById(id),{items,order}=JSON.parse(e('archive').textContent)
   let count=0,pairs=0,jumps=0,quality=0,misses=0
   for(const [site,item] of Object.entries(items)){
     e('site').value=site;e('site').dispatchEvent(new Event('change'))
     const buttons=Array.from(e('tabs').querySelectorAll('button'))
     for(const button of buttons){
       const tag=button.dataset.id,trial=item.runs[tag]
       if(!trial){if(!button.disabled)throw Error('missing run');continue}
       button.click()
       if(button.disabled||button.getAttribute('aria-pressed')!=='true'||e('scene').value!==tag||
         !e('name').textContent.includes(site)||!e('verdict').classList.contains(trial.status))throw Error(site+tag)
       if((tag==='native')!==e('clock').textContent.includes('实录时延'))throw Error('assumption')
       if(tag==='odd'&&trial.fields.complete==='1'&&!e('verdict').textContent.includes('漏检'))throw Error('unmarked return')
       if(trial.status==='miss')misses++
       if(trial.fields.zero_ms==='0'&&e('zero').textContent!=='0 ms')throw Error('zero')
       if(!trial.fields.zero_ms&&e('zero').textContent!=='—')throw Error('absent')
       if(!e('location')||/NaN|undefined/.test(e('room').innerHTML+e('wave').innerHTML))throw Error('geometry')
       if(!!trial.jpeg===e('evidence').hidden)throw Error('rear evidence')
       for(const b of e('goto').children){
         b.click()
         if(!b.textContent.endsWith(e('stamp').textContent))throw Error('jump')
         jumps++
       }
       for(const b of e('quality').children){
         b.click()
         if(b.getAttribute('aria-pressed')!=='true'||!b.title.endsWith(e('stamp').textContent))throw Error('JPEG timeline')
         quality++
       }
       for(const i of [0,+e('seek').max]){
         e('seek').value=i;e('seek').dispatchEvent(new Event('input'))
         if(e('stamp').textContent!==((trial.begin+20*i)/1000).toFixed(3)+' s')throw Error('bounds')
       }
       count++
     }
     for(const target of ['seven','odd','cycle','four']){
       const b=document.querySelector('[data-pair='+target+']')
       if(b.disabled===!!item.runs[target])throw Error('comparison')
       if(!b.disabled){b.click();if(e('scene').value!==target)throw Error('pair');pairs++}
     }
   }
   if(count!==order.length)throw Error('incomplete matrix')
   return {count,sites:Object.keys(items).length,pairs,jumps,quality,misses}
 })
 assert.ok(results.count>0)
 if(results.count===448)assert.deepEqual([results.sites,results.pairs,results.quality],[32,128,1280])
 await page.selectOption('#site','V702')
 await page.click('[data-id=odd]')
 for(const width of [1366,390,320]){
    await page.setViewportSize({width,height:920})
    await page.evaluate(()=>document.getElementById('rear').decode())
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
    await page.evaluate(()=>document.activeElement.blur())
    await page.screenshot({path:join(out,width+'.png'),fullPage:true})
    const value=await page.inputValue('#seek')
    await page.focus('#seek');await page.keyboard.press('ArrowRight')
    assert.equal(+(await page.inputValue('#seek')),+value+1)
    await page.keyboard.press('ArrowLeft')
 }
 await page.selectOption('#scene','native')
 assert.ok((await page.textContent('#clock')).includes('实录'))
 await page.selectOption('#scene','clean')
 assert.ok((await page.textContent('#clock')).includes('假设'))
 assert.deepEqual(errors,[])
 console.log('PASS',results.count,'trials',JSON.stringify(results),'1366/390/320 px, no external requests')
}finally{await browser.close()}
