const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const {chromium}=require(process.env.PW||'~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,1024,768,320]){
   const page=await browser.newPage({viewport:{width,height:970},offline:true,reducedMotion:'reduce'})
   page.setDefaultTimeout(6000)
   const errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
   await page.goto(pathToFileURL(process.argv[2]).href)
   assert.deepEqual(errors,[])
   assert.equal(await page.textContent('#time'),'7.600 s')
   if(process.env.VIEW_CAPTURE&&[1440,390].includes(width))await page.screenshot({path:process.env.VIEW_CAPTURE+'/'+width+'.png',fullPage:true})
   await page.click('#next')
   await page.click('#prev')
   assert.equal(await page.getAttribute('[data-phase="900"]','aria-pressed'),'true')
   await page.getByRole('button',{name:'首次横穿',exact:true}).click()
   assert.equal(await page.textContent('#time'),'9.918 s')
   await page.focus('#seek')
   await page.keyboard.press('ArrowLeft')
   assert.equal(await page.textContent('#time'),'9.898 s')
   await page.keyboard.press('Shift+ArrowRight')
   assert.equal(await page.textContent('#time'),'9.8985 s')
   await page.click('#play')
   await page.waitForFunction(()=>Number(document.getElementById('seek').value)>9990)
   await page.click('#play')
   await page.click('#reset')
   assert.equal(await page.textContent('#time'),'0.000 s')
   assert.equal(await page.locator('#grid button').count(),24)
   await page.click('#findOverlap')
   await page.click('#findFail')
   await page.locator('#grid button').last().click()
   assert.equal(await page.textContent('#number'),'24 / 24')
   await page.click('summary')
   const stats=await page.evaluate(()=>{
    const q=id=>document.getElementById(id),db=JSON.parse(q('evidence').textContent)
    const check=(v,k)=>{if(!v)throw new Error(k)}
    let n=0,active=0,moving=0
    for(const [s,layout] of Object.entries(db)){
     q('site').value=s;q('site').dispatchEvent(new Event('change'))
     for(const t of layout.cases){
      document.querySelector('[data-phase="'+t.phase+'"]').click()
      document.querySelector('[data-kind="'+t.kind+'"]').click()
      check(q('title').textContent.includes(s)&&q('title').textContent.includes(t.phase+' ms'),'selection')
      check(document.documentElement.scrollWidth<=innerWidth,'overflow')
      for(const [i,key] of ['forecast','reference'].entries()){
       const r=t[key]
       check(r.poses.length===1001,'pose count')
       check(q('proof').textContent.includes(r.trace),'trace')
       const cell=q('events').rows[3].cells[i+1]
       if(r.entry==null)check(cell.textContent==='未入区','missing entry')
       else{cell.querySelector('button').click();check(Number(q('seek').value)===r.entry,'entry')}
       check(Math.abs(Number(q('events').rows[6].cells[i+1].textContent)*1000-r.overlap)<1e-7,'overlap')
       check(Math.abs(Number(q('events').rows[5].cells[i+1].textContent)*1000-r.lead)<1e-7,'lead')
       if(r.overlap>0)moving++
      }
      if(t.forecast.rows.pause.length)active++
      n++
     }
    }
    return {n,active,moving}
   })
   assert.deepEqual(stats,{n:24,active:12,moving:8})
   assert.deepEqual(errors,[])
   console.log(width,stats)
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
