const assert=require('node:assert/strict'),fs=require('node:fs')
const {pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 const truth=JSON.parse(fs.readFileSync(process.argv[2]+'/返航轨迹.json','utf8'))
 try{
  for(const width of [1440,390,1024,768,320]){
   const events=[]
   const page=await browser.newPage({viewport:{width,height:1090},offline:true,reducedMotion:'reduce'})
   page.on('pageerror',e=>events.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))events.push(r.url().slice(0,100))})
   await page.goto(pathToFileURL(process.argv[2]+'/返航对照.html').href)
   assert.deepEqual(events,[])
   assert.equal(await page.locator('#site option').count(),32)
   assert.equal(await page.locator('#group option').count(),3)
   assert.equal(await page.locator('#grid button').count(),32)
   assert.equal(truth.length,96)
   const errors=await page.evaluate(rows=>{
     const q=id=>document.getElementById(id), failures=[]
     function change(x,value){q(x).value=value;q(x).dispatchEvent(new Event('change'))}
     for(const r of rows){
       change('group',r.after.group);change('site',r.after.site)
       const ok=(v,why)=>{if(!v)failures.push(r.after.group+r.after.site+why)}
       ok(document.documentElement.scrollWidth<=innerWidth,'overflow')
       ok(q('slider').disabled===(r.after.start===null),'missing')
       ok(q('grid').querySelector('[aria-pressed=true]').textContent===r.after.site,'choice')
       for(const k of ['before','after']){
         const a=r[k]
         ok(q(k).textContent.includes((a.end_ms/1000).toFixed(1)),'duration')
         ok(q(k).textContent.includes(a.lens==null?'—':a.lens.toFixed(3)),'min lens')
         for(const p of a.points)ok(p[1]>=0.60&&p[1]<3.3&&p[2]>3.27&&p[2]<7.93,'bounds')
       }
       for(const tick of [0,Math.floor(q('slider').max/2),Number(q('slider').max)]){
         q('slider').value=tick;q('slider').dispatchEvent(new Event('input'))
         for(const k of ['before','after']){
           const a=r[k],p=a.points[tick]
           ok(q(k).textContent.includes(p?p[4].toFixed(3):a.start===null?'未到达':'已结束'),'time')
         }
         ok(!q('chart').innerHTML.match(/undefined|NaN/),'finite')
       }
       q('focus').click()
       if(r.before.points.length){
         ok(Math.min(...r.before.points.map(t=>t[4]))===r.before.points[+q('slider').value][4],'focus')
       }
     }
     return failures.slice(0,5)
   },truth)
   assert.deepEqual(errors,[]);assert.deepEqual(events,[])
   await page.selectOption('#group','空场')
   await page.locator('#grid button').first().click()
   assert.equal(await page.inputValue('#site'),'W101')
   if([1440,390].includes(width))await page.screenshot({path:process.argv[2]+'/preview'+width+'.png',fullPage:true})
   console.log(width,'MATCH',truth.length)
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
