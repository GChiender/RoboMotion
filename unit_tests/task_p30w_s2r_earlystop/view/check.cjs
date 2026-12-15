const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const {chromium} = require(process.env.PW || '~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,1024,768,320]){
   const page=await browser.newPage({viewport:{width,height:980},offline:true,reducedMotion:'reduce'})
   page.setDefaultTimeout(6000)
   const errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
   await page.goto(pathToFileURL(process.argv[2]).href)
   assert.deepEqual(errors,[])
   assert.equal(await page.textContent('#bad'),'6 → 2')
   assert.equal(await page.textContent('#refused'),'0 → 4')
   assert.equal(await page.textContent('#visits'),'96')
   const capture=async name=>{
    if(process.env.VIEW_CAPTURE && [1440,390,320].includes(width))
     await page.screenshot({path:process.env.VIEW_CAPTURE+'/'+width+'-'+name+'.png',fullPage:true})
   }
   await capture('panel')
   assert.equal(await page.locator('[data-task]').count(),40)
   await page.click('#error')
   assert.equal(await page.inputValue('#task'),'V905_base_falsegreen')
   await page.click('#deny')
   assert.equal(await page.inputValue('#task'),'V901_guard_damage')
   await page.selectOption('#task','V901_guard_stuck')
   await page.click('#peer')
   assert.equal(await page.inputValue('#task'),'V901_guard_normal')
   await page.selectOption('#task','V901_guard_replay')
   await page.click('#peer')
   assert.equal(await page.inputValue('#task'),'V901_guard_identical')
   if(width===1440){
    await page.click('#play')
    await page.waitForFunction(()=>document.querySelector('#panelTitle').textContent.includes('第 2 站'))
    await page.click('#play')
   }
   await page.click('summary')
   const stats=await page.evaluate(async()=>{
    const q=id=>document.getElementById(id),db=JSON.parse(q('evidence').textContent)
    const check=(v,k)=>{if(!v)throw new Error(k)}
    let visits=0,signed=0,refused=0,wrong=0
    const buttons=Array.from(document.querySelectorAll('button[data-task]'))
    check(new Set(buttons.map(b=>b.dataset.task)).size===40,'unique')
    for(const button of buttons){
     button.click()
     const id=button.dataset.task,t=db.tasks[id]
     check(q('task').value===id && button.getAttribute('aria-pressed')==='true','current')
     check(q('run').textContent.includes(t.site) && button.textContent===t.result,'outcome')
     if(t.result==='故障误签')wrong++
     const stops=document.querySelectorAll('#stationBar button')
     check(Array.from(stops).filter(b=>!b.disabled).length===t.stations.length,'visited')
     for(const [n,x] of t.stations.entries()){
      document.querySelectorAll('#stationBar button')[n].click()
      const photo=q('photo');await photo.decode()
      check(photo.naturalWidth===192 && photo.naturalHeight===116,'decode')
      check(photo.src==='data:image/png;base64,'+db.images[x.digest],'evidence')
      check(q('proof').textContent.includes(x.digest)&&q('proof').textContent.includes(x.action),'proof')
      check(q('status').textContent.includes(x.result),'signature')
      check(q('truth').textContent.includes(x.expected==='alarm'?'故障':'正常'),'expected')
      check(document.documentElement.scrollWidth<=innerWidth,'overflow '+id)
      for(const [i,rule] of ['base','guard'].entries()){
       const row=q('paired').tBodies[0].rows[i]
       const event=db.tasks[t.site+'_'+rule+'_'+t.scene].stations[n]
       check(row.cells[2].textContent===(event?event.result:'无记录'),'paired')
      }
      if(x.signed===null)refused++;else signed++
      visits++
     }
    }
    return {visits,signed,refused,wrong}
   })
   assert.deepEqual(stats,{visits:96,signed:72,refused:24,wrong:8})
   await page.click('#gyroBtn')
   assert.equal(await page.locator('#turn tbody tr').count(),8)
   assert.match(await page.textContent('#mae'),/1.4181° → 1.3103°/)
   await capture('turn')
   await page.click('#full')
   assert.match(await page.textContent('#mae'),/1.7894° → 1.6816°/)
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
   await page.click('#short')
   await page.click('#panelsBtn')
   assert.deepEqual(errors,[])
   console.log(width,stats)
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
