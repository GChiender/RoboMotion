const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const {chromium}=require(process.env.PW||'~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 const preview=process.argv[3]==='--pilot'
 try{
  for(const width of [1440,390,1024,768,320]){
   const errors=[]
   const page=await browser.newPage({viewport:{width,height:980},offline:true,reducedMotion:'reduce'})
   page.setDefaultTimeout(10000)
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,100))})
   await page.goto(pathToFileURL(process.argv[2]).href)
   assert.deepEqual(errors,[])
   assert.equal(await page.locator('body').textContent().then(t=>t.includes('闭环新值为占位数据')),preview)
   assert.equal(await page.locator('#gallery img').count(),3)
   assert.equal(await page.locator('iframe,video').count(),0)
   assert.equal(await page.locator('#sample option').count(),92)
   assert.equal(await page.locator('#site option').count(),32)
   const capture=async label=>{
    if(process.env.VIEW_CAPTURE&&[1440,390,320].includes(width))
      await page.screenshot({path:process.env.VIEW_CAPTURE+'/'+label+width+'.png',fullPage:true})
   }
   const initial=await page.inputValue('#sample')
   await page.click('#next')
   assert.notEqual(await page.inputValue('#sample'),initial)
   await page.click('#prev')
   assert.equal(await page.inputValue('#sample'),initial)
   await capture('image')
   await page.click('#overlayBtn')
   assert.equal(await page.locator('#gallery circle').count(),216)
   await capture('overlay')
   for(const v of ['old','lit','cover']){
    await page.click('[data-variant='+v+'] .picture')
    assert.equal(await page.isVisible('dialog'),true)
    assert.equal(await page.locator('#photo').getAttribute('src'),await page.locator('#img-'+v).getAttribute('src'))
    assert.equal(await page.locator('#bigOverlay circle').count(),72)
    await page.click('#toggleZoom')
    assert.equal(await page.locator('#bigOverlay circle').count(),0)
    await page.click('#toggleZoom')
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
    await page.click('#close')
   }
   await page.click('#overlayBtn')
   await page.click('summary')
   const samples=await page.evaluate(async()=>{
    const $=id=>document.getElementById(id),all=s=>Array.from(document.querySelectorAll(s))
    const check=(v,msg)=>{if(!v)throw new Error(msg)}
    const db=JSON.parse($('data').textContent),n=db.samples.length
    const expected={all:n,changed:0,same:0,front:0,rear:0,last:0}
    for(const f of db.samples){
     expected[f.lit.code===2?'same':'changed']++
     expected[f.cam===1?'rear':'front']++
     expected.last+=+f.link.startsWith('terminal')
    }
    for(const b of all('[data-filter]')){
     const count=expected[b.dataset.filter]
     check(b.disabled===!count,'available filter')
     if(count){b.click();check($('sample').options.length===count,'filter count')}
    }
    document.querySelector('[data-filter=all]').click()
    const canvas=document.createElement('canvas');canvas.width=96;canvas.height=54
    const ctx=canvas.getContext('2d',{willReadFrequently:true})
    let decoded=0,covered=0,pixels=0,probes=0
    const cards=all('[data-variant]')
    for(const [i,f] of db.samples.entries()){
     $('sample').value=i;$('sample').dispatchEvent(new Event('change'))
     check($('sampleTitle').textContent.includes(f.site)&&$('sampleTitle').textContent.includes(f.group),'title')
     check($('sampleTitle').textContent.includes((f.stamp_ms/1000).toFixed(3)+' s'),'exposure')
     check($('frameSource').textContent.includes(f.slot_ms+' ms'),'slot')
     check($('proof').textContent.includes(db.source)&&$('proof').textContent.includes(f.id),'board')
     covered+=+(f.cover.code===2)
     for(const card of cards){
      const key=card.dataset.variant,frame=f[key],im=card.querySelector('img')
      await im.decode();decoded++
      check(im.naturalWidth===96&&im.naturalHeight===54,'dimensions')
      check(im.src==='data:image/png;base64,'+db.images[frame.image],'source')
      check(card.querySelector('.badge').textContent.endsWith(String(frame.code)),'classification')
      check($('proof').textContent.includes(frame.pixels)&&$('proof').textContent.includes(frame.image),'digest')
      if(innerWidth===1440){
       ctx.drawImage(im,0,0)
       const rgba=ctx.getImageData(0,0,96,54).data,rgb=new Uint8Array(96*54*3)
       for(let a=0,b=0;a<rgba.length;a+=4){rgb[b++]=rgba[a];rgb[b++]=rgba[a+1];rgb[b++]=rgba[a+2]}
       const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',rgb)),x=>x.toString(16).padStart(2,'0')).join('')
       check(digest===frame.pixels,'decoded hash')
       pixels++
      }
     }
     for(const b of all('[data-side]')){
      b.click()
      const side=+b.dataset.side
      const j=i%12
      cards[i%3].querySelectorAll('[data-col]')[j].click()
      check($('column').textContent==='第 '+(side*84+j)+' 列','column label')
      for(const [m,key] of db.variants.entries()){
       const grid=cards[m].querySelectorAll('[data-col]'),f0=f[key]
       check(Array.from(grid).filter(e=>e.classList.contains('flat')).length===f0.counts[side],'flat counts')
       check(grid[j].getAttribute('aria-pressed')==='true','active column')
       const row=$('probeTable').tBodies[0].rows[m]
       const vals=[...f0.diffs[side][j],f0.span[side][j]]
       check(vals.every((x,k)=>Number(row.cells[k+1].textContent)===x),'values')
       probes++
      }
     }
     check(document.documentElement.scrollWidth<=innerWidth,'image width '+f.id)
    }
    check($('remaining').textContent===expected.same+'/'+n&&$('covered').textContent===covered+'/'+n,'classification counts')
    return {decoded,pixels,covered,probes,...expected}
   })
   assert.equal(samples.decoded,276)
   assert.equal(samples.probes,552)
   assert.equal(samples.pixels,width===1440?276:0)
   await page.click('#toRun')
   assert.equal(await page.isVisible('#closed'),true)
   await page.click('#nextSite')
   await page.click('#prevSite')
   await page.selectOption('#site','W116')
   await page.click('[data-group=单穿]')
   await capture('loop')
   const results=await page.evaluate(()=>{
    const $=id=>document.getElementById(id),all=s=>Array.from(document.querySelectorAll(s))
    const db=JSON.parse($('data').textContent)
    const check=(v,msg)=>{if(!v)throw new Error(msg)}
    let runs=0,complete=0,passed=0,old=0,jumps=0
    const sites=all('[data-site]')
    check(new Set(sites.map(b=>b.dataset.site)).size===32,'sites')
    for(const t of all('[data-scope]')){
     t.click()
     check(t.getAttribute('aria-pressed')==='true','group')
     check($('tinySummary').tBodies[0].rows.length===6,'narrow table')
    }
    for(const b of sites){
     b.click()
     const site=b.dataset.site
     check($('site').value===site,'map')
     for(const g of all('[data-group]')){
      g.click()
      const group=g.dataset.group,r=db.tasks[site][group]
      runs++;complete+=r.lit.complete;passed+=r.lit.qualified;old+=r.old.qualified
      check($('trial').textContent.includes(site)&&$('trial').textContent.includes(group),'trial')
      const m=$('matrix').tBodies[0].rows
      for(const [i,v] of [r.old,r.lit].entries()){
       const cell=j=>m[j].cells[i+1].textContent
       check(cell(1)===v.status&&cell(2)===v.panels+'/3','end state')
       check(+cell(4)===v.unknown&&+cell(5)===v.restarts&&+cell(6)===v.extra,'stops')
       check(cell(7)===(v.wait_ms/1000).toFixed(2)&&+cell(8)===v.terminal,'wait')
      }
      const links=all('[data-jump]')
      check(links.length===r.samples.length,'linked images')
      for(const a of links){
       a.click();jumps++
       check(!$('diagnostic').hidden&&$('sample').value===a.dataset.jump,'sample jump')
       $('toRun').click()
       check(!$('closed').hidden&&$('trial').textContent.includes(site)&&$('trial').textContent.includes(group),'return')
      }
      check(document.documentElement.scrollWidth<=innerWidth,'result width '+site)
     }
    }
    check($('accepted').textContent===old+'/'+runs+' → '+passed+'/'+runs,'qualified')
    return {runs,jumps,old,passed,complete}
   })
   assert.equal(results.runs,96)
   assert.equal(results.jumps,92)
   assert.deepEqual(errors,[])
   console.log(width,JSON.stringify({...samples,...results}))
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
