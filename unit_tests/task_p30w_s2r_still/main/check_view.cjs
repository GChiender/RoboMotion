const assert=require('node:assert/strict'),fs=require('node:fs')
const {pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  let root=process.argv[2]
  const rows=JSON.parse(fs.readFileSync(root+'/姿态/核验/复盘.json','utf8'))
  for(const width of [1440,390,1024,768,320]){
   const events=[]
   const page=await browser.newPage({viewport:{width,height:940},offline:true,reducedMotion:'reduce'})
   page.on('pageerror',e=>events.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))events.push(r.url().slice(0,100))})
   await page.goto(pathToFileURL(root+'/驻停对照.html').href)
   assert.deepEqual(events,[])
   assert.equal(await page.locator('#angle option').count(),2)
   assert.equal(await page.locator('#rear option').count(),32)
   const issues=await page.evaluate(rows=>{
     const err=[], by=x=>document.getElementById(x)
     for(const [sets,select,id] of [[rows.angles,'angle','angles'],[rows.rear,'rear','trace']]){
       for(const site of new Set(sets.map(r=>r.site))){
         by(select).value=site;by(select).dispatchEvent(new Event('change'))
         const t=by(id),check=(pass,k)=>{if(!pass)err.push(site+' '+k)}
         check(document.documentElement.scrollWidth<=innerWidth,'width')
         check(t.querySelector('svg').getAttribute('aria-label').includes(site),'site')
         for(const r of sets.filter(x=>x.site===site)){
          const expected=id==='angles'?[r.value.toFixed(5)]:[r.shift_mm.toFixed(3),r.after_peak.toFixed(3),String(r.quiet_ms+200)]
          for(const value of expected)check(t.querySelector('table').textContent.includes(value),'cell '+value)
         }
         if(id==='trace')by('after').click()
         check(!/NaN|undefined|Infinity/.test(t.innerHTML),'plot')
         const input=t.querySelector('input[type=range]')
         for(const k of [0,input.max]){
            input.value=k;input.dispatchEvent(new Event('input'))
            check(t.querySelector('output').textContent.includes('ms'),'time')
         }
       }
     }
     return err
   },rows)
   assert.deepEqual(issues.slice(0,4),[])
   await page.selectOption('#rear','W106')
   await page.locator('#after').check()
   await page.selectOption('#angle','W105')
   if(width===1440||width===390)await page.screenshot({path:root+'/preview'+width+'.png',fullPage:true})
   assert.deepEqual(events,[])
   console.log(width,'MATCH 2 + 32')
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
