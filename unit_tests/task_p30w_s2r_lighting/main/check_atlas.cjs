const assert=require('node:assert/strict'),fs=require('node:fs')
const {pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,1024,768,320]){
   const events=[]
   const page=await browser.newPage({viewport:{width,height:1040},offline:true,reducedMotion:'reduce'})
   page.on('pageerror',e=>events.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))events.push(r.url().slice(0,100))})
   await page.goto(pathToFileURL(process.argv[2]+'/巡检环境.html').href)
   assert.deepEqual(events,[])
   const list=page.locator('#list button[data-id]')
   assert.equal(await list.count(),396)
   assert.equal(await page.locator('#family option').count(),108)
   assert.match(await page.locator('#detail').innerText(),/W101/)
   await page.screenshot({path:process.argv[2]+'/previewAtlas'+width+'.png',fullPage:true})
   const failures=await page.evaluate(()=>{
     const fail=[], id=x=>document.getElementById(x)
     for(const v of [...document.querySelectorAll('#list button[data-id]')].map(b=>b.dataset.id)){
       document.querySelector('#list button[data-id="'+v+'"]').click()
       const detail=id('detail'),t=detail.textContent
       if(!t.includes(v)||!detail.querySelector('svg')||document.documentElement.scrollWidth>innerWidth)fail.push(v+' view')
       if((t.match(/rerun\.sh run 改线/g)||[]).length!==(v.startsWith('W')?3:0))fail.push(v+' cli')
     }
     return fail
   })
   assert.deepEqual(failures.slice(0,3),[])
   await page.locator('#search').fill('W105')
   assert.equal(await list.count(),1)
   await page.locator('#search').fill('')
   await page.locator('#recent').check()
   assert.equal(await list.count(),32)
   await page.locator('#recent').uncheck()
   await page.locator('#family').selectOption({label:'纸品生产'})
   assert.ok((await list.count())>0 && (await list.count())<396)
   assert.deepEqual(events,[])
   console.log(width,'MATCH atlas 396')
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
