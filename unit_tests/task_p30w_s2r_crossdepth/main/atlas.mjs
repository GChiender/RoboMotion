import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { mkdirSync } from 'node:fs'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
  paths:[new URL('../../../Tools/robodog_lab/web',import.meta.url).pathname,
         home+'/Workspace/RoboDog/Tools/robodog_lab/web',
         home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [file,dir,mode]=process.argv.slice(2)
const fixture=mode==='fixture'
const size=fixture?2:32
mkdirSync(dir,{recursive:true})
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try{
 const page=await browser.newPage({offline:true,viewport:{width:1366,height:910}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('request',r=>{if(!r.url().startsWith('file:')&&!r.url().startsWith('data:'))errors.push(r.url())})
 await page.goto(pathToFileURL(file).href,{timeout:90000})
 assert.deepEqual(errors,[])
 const count=await page.locator('#list button').count()
 assert.equal(count,size)
 assert.equal(await page.locator('#total').textContent(),String(size))
 const sample=await page.locator('#room').inputValue()
 await page.screenshot({path:dir+'/desktop.png',fullPage:true})
 const scans=await page.evaluate(async n=>{
   const all=JSON.parse(document.getElementById('evidence').textContent)
   const $=s=>document.querySelector(s)
   const ok=(c,note)=>{if(!c)throw new Error(note)}
   const pick=(e,v)=>{e.value=v;e.dispatchEvent(new Event('change'))}
   const setClock=t=>{$('#clock').value=t;$('#clock').dispatchEvent(new Event('input'))}
   let seen=0,snaps=0,unfinished=0,reviews=0,both=0
   for(let i=0;i<n;i++){
     const x=all[i]
     pick($('#room'),String(i))
     ok($('#list button[aria-pressed=true]').textContent===x.site,'wrong room')
     ok($('#status').textContent.includes(x.passed?'三组通过':'待复核'),'wrong risk')
     reviews+=Number(!x.passed)
     ok(x.runs.map(r=>r.arm).join(',')==='0,4,5.5','arm drift')
     const longest=Math.max(...x.runs.map(r=>r.end))
     for(let j=0;j<3;j++){
       const r=x.runs[j]
       const button=$('#series').children[j]
       setClock(20)
       button.click()
       ok($('#clock').value==='20'&&button.getAttribute('aria-pressed')==='true','clock or selection')
       ok($('#comparison').children.length===2&&$('#comparison').textContent.includes(String(r.pair[1].duration)+' ms'),'exposure values')
       $('#jump').click()
       ok(Math.abs(Number($('#clock').value)-r.pair[1].entry)<=10,'actual entry')
       ok($('#notice').textContent.includes(r.complete?'已完成':'未完成'),'completion')
       ok($('#photoTitle').textContent.startsWith(r.arm+' ms'),'wrong pictures')
       ok($('#photos').children.length===3,'station count')
       const shots=Array.from(document.querySelectorAll('#photos button'))
       ok(shots.length===r.photos.length,'unexpected image count')
       await Promise.all(shots.map(b=>b.querySelector('img').decode()))
       for(let k=0;k<shots.length;k++){
         const target=r.photos[k],b=shots[k]
         b.click()
         ok(+$('#clock').value===target.ms&&b.getAttribute('aria-pressed')==='true','wrong capture time')
         ok(b.innerText.includes(target.ok?'已签收':'未签收'),'wrong station status')
         ok($('#stamp').textContent===(target.ms/1000).toFixed(2)+' s','wrong timestamp')
         ok(b.querySelector('img').src.endsWith(target.image),'wrong source')
         snaps++
       }
       $('#peak').click()
       ok(+$('#clock').value===x.runs[j||1].peakMs,'peak')
       $('#first').click()
       ok(+$('#clock').value===20,'first')
       $('#full').click()
       ok(+$('#clock').value===longest,'end')
       ok(($('#pin'+j).style.display==='none')===(longest>r.end),'extrapolated ended run')
       ok($('#current').getAttribute('points').length>0,'empty trail')
       unfinished+=Number(!r.complete)
       both+=Number(r.end<longest)
       seen++
     }
   }
   return {seen,snaps,unfinished,reviews,both}
 },size)
 assert.equal(scans.seen,3*size)
 if(fixture)assert.deepEqual(scans,{seen:6,snaps:15,unfinished:1,reviews:1,both:1})
 await page.setViewportSize({width:360,height:780})
 await page.click('#next')
 assert.equal(await page.locator('#room').inputValue(),'0')
 await page.click('#prev')
 assert.equal(await page.locator('#room').inputValue(),String(size-1))
 await page.selectOption('#room',sample)
 const valid=await page.evaluate(()=>{
   const fit=()=>document.documentElement.scrollWidth<=360
   for(const btn of document.querySelectorAll('#series button')){
      btn.click()
      if(!fit())return false
   }
   return true
 })
 assert.equal(valid,true)
 await page.locator('#list button').nth(Number(sample)).click()
 await page.screenshot({path:dir+'/mobile.png',fullPage:true})
 assert.deepEqual(errors,[])
 console.log('PASS '+size+' maps, '+scans.seen+' trajectories, '+scans.snaps+' station captures, '+scans.reviews+' review, '+scans.unfinished+' unfinished, '+scans.both+' shorter clocks, offline scrub, 1366 and 360 px')
}finally{await browser.close()}
