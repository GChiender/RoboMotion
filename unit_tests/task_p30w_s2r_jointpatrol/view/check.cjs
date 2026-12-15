const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const {chromium} = require(process.env.PW || '~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,1024,768,320]){
   const page=await browser.newPage({viewport:{width,height:980},offline:true,reducedMotion:'reduce'})
   page.setDefaultTimeout(10000)
   const errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,150))})
   await page.goto(pathToFileURL(process.argv[2]).href)
   assert.deepEqual(errors,[])
   const capture=async name=>{
    if(process.env.VIEW_CAPTURE && [1440,390,320].includes(width))
     await page.screenshot({path:process.env.VIEW_CAPTURE+'/'+width+'-'+name+'.png',fullPage:true})
   }
   await capture('route')
   assert.equal(await page.locator('#site option').count(),32)
   const first=await page.inputValue('#site')
   await page.click('#next')
   assert.notEqual(await page.inputValue('#site'),first)
   await page.click('#prev')
   assert.equal(await page.inputValue('#site'),first)
   await page.selectOption('#site',{index:1})
   await page.click('#start')
   assert.equal(await page.inputValue('#seek'),'0')
   await page.press('#seek','Shift+ArrowRight')
   assert.equal(await page.inputValue('#seek'),'0.5')
   await page.click('#play')
   await page.waitForFunction(()=>+document.getElementById('seek').value>20)
   await page.click('#play')
   await page.click('summary')
   const stats = await page.evaluate(async()=>{
    const q=id=>document.getElementById(id),db=JSON.parse(q('evidence').textContent)
    const all=s=>Array.from(document.querySelectorAll(s))
    const check=(v,k)=>{if(!v)throw new Error(k)}
    let visits=0,signed=0,refused=0,wrong=0,passed=0,complete=0,faults=0,strict=0,regular=0,dynamic=0
    const buttons=all('button[data-site]'),photos=new Set()
    check(new Set(buttons.map(b=>b.dataset.site)).size===32,'unique sites')
    check(getComputedStyle(q('site')).color!==getComputedStyle(q('site')).backgroundColor,'selector')
    check(all('#overview tbody tr').length===3,'overview')
    for(const b of all('[data-filter]')){
     b.click()
     const visible=buttons.filter(b=>!b.hidden).length
     check(q('siteCounts').textContent===visible+' / 32','filter')
     if(b.dataset.filter==='fault')check(visible===8,'fault coverage')
    }
    document.querySelector('[data-filter=all]').click()
    for(const button of buttons){
     button.click()
     const id=button.dataset.site,s=db.sites[id]
     check(q('site').value===id && button.getAttribute('aria-pressed')==='true','current')
     check(q('title').textContent.includes(id)&&q('title').textContent.includes(s.label),'title')
     check(q('plan').points.length===s.route.length,'plan')
     for(const [kind,t] of Object.entries(s.runs)){
      const choice=document.querySelector('button[data-kind="'+kind+'"]')
      check(!choice.hidden,'mode')
      if(kind==='fault')document.querySelector('button[data-fault="'+id+'"]').click()
      else choice.click()
      check(choice.getAttribute('aria-pressed')==='true'&&q('site').value===id,'choice')
      check(q('result').textContent===(t.fault?t.fault.verdict:t.outcome),'outcome')
      check(q('actual').points.length>0,'measured path')
      check(+q('seek').max===t.clock.end_ms && q('safety').hidden===!t.actor,'time limits')
      for(const hash of [t.trace,t.peaks,t.panel,t.case,t.log,s.shape,s.grid])
       check(hash.length===64 && q('proof').textContent.includes(hash),'hash')
      if(t.fault){faults++;refused+=+(t.fault.verdict==='正确拒签');wrong+=+(t.fault.verdict==='故障误签')}
      else {regular++;complete+=t.complete;passed+=t.passed}
      if(t.actor){
       dynamic++;strict+=+(t.strict===1)
       check(q('axis').tBodies[0].rows.length===5,'layers')
       for(const [i,g] of t.layers.entries())
        check(q('axis').tBodies[0].rows[i].cells[2].textContent===String(g.lead??'—'),'lead')
       check(q('strict').textContent===(t.strict===1?'停车达标':t.strict===0?'停车未达':'覆盖不足'),'pause')
      }
      for(const jump of all('#marks button')){
       jump.click()
       check(+q('seek').value===+jump.dataset.ms,'timeline '+id+' '+jump.textContent)
       check(!q('body').getAttribute('transform').includes('NaN'),'pose')
       if(jump.textContent.startsWith('计划首穿'))
        check(q('target').getAttribute('visibility')==='visible','target')
      }
      check(q('phase').textContent===t.outcome&&q('trail').points.length===q('actual').points.length,'end')
      const frames=all('#visits button')
      check(frames.length===3&&frames.filter(b=>!b.disabled).length===t.visits.length,'no invented visits')
      for(const x of t.visits){
       const b=frames[x.n-1],image=b.querySelector('img')
       check(image.src==='data:image/png;base64,'+db.images[x.digest],'evidence')
       check(b.textContent.includes(x.result),'signature')
       if(!photos.has(x.digest)){
        photos.add(x.digest);b.click()
        const photo=q('image');await photo.decode()
        check(q('photo').open&&photo.naturalWidth===192&&photo.naturalHeight===116,'decode')
        check(q('imageHash').textContent.includes(x.digest)&&q('imageHash').textContent.includes(x.action),'proof')
        check(q('caption').textContent.includes(x.result)&&!q('caption').textContent.includes('undefined'),'receipt')
        check(document.documentElement.scrollWidth<=innerWidth,'dialog overflow')
        q('inspectTime').click()
        check(!q('photo').open&&+q('seek').value===x.ms,'jump')
       }
       visits++;signed+=+(x.signed!==null)
      }
      check(document.documentElement.scrollWidth<=innerWidth,'overflow '+id+' '+kind)
     }
    }
    check(q('passed').textContent===passed+'/96'&&q('complete').textContent===complete+'/96','total')
    check(q('haltRate').textContent.startsWith(strict+'/64 '),'strict')
    check(q('rejections').textContent===refused+'/8','refusals')
    return {regular,dynamic,strict,passed,complete,faults,refused,wrong,visits,signed,photos:photos.size}
   })
   assert.equal(stats.regular,96);assert.equal(stats.dynamic,64);assert.equal(stats.faults,8)
   await page.click('summary')
   await page.click('#faultList button')
   await capture('fault')
   assert.deepEqual(errors,[])
   console.log(width,JSON.stringify(stats))
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
