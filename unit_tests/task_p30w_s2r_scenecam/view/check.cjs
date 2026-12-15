const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const {chromium}=require(process.env.PW||'~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 const n=Number(process.argv[3]||32)
 try{
  for(const width of [1440,390,1024,768,320]){
   const errors=[]
   const page=await browser.newPage({viewport:{width,height:980},offline:true,reducedMotion:'reduce'})
   page.setDefaultTimeout(12000)
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,100))})
   await page.goto(pathToFileURL(process.argv[2]).href)
   assert.deepEqual(errors,[])
   assert.equal(await page.locator('button[data-site]').count(),n)
   assert.equal(await page.locator('#site option').count(),n)
   assert.equal(await page.locator('#lenses img').count(),2)
   assert.equal(await page.locator('video,iframe').count(),0)
   const first=await page.inputValue('#site')
   if(n>1){
    await page.click('#next')
    assert.notEqual(await page.inputValue('#site'),first)
    await page.click('#prev')
    assert.equal(await page.inputValue('#site'),first)
   }
   await page.selectOption('#site','W101')
   await page.click('[data-test=后向]')
   const capture=async tag=>{
    if(process.env.VIEW_CAPTURE&&[1440,320,390].includes(width))
     await page.screenshot({path:process.env.VIEW_CAPTURE+'/'+width+'-'+tag+'.png',fullPage:true})
   }
   await capture('arrival')
   const selected=()=>page.locator('[data-frame][aria-pressed=true]')
   await selected().press('Home')
   assert.equal(await selected().getAttribute('data-frame'),'0')
   await selected().press('ArrowRight')
   assert.equal(await selected().getAttribute('data-frame'),'1')
   await page.click('#back')
   assert.equal(await selected().getAttribute('data-frame'),'0')
   await page.click('#forward')
   assert.equal(await selected().getAttribute('data-frame'),'1')
   for(const id of ['alert','lock']){
    if(await page.isEnabled('#'+id))await page.click('#'+id)
   }
   for(const i of [0,1]){
    await page.click('[data-lens="'+i+'"]')
    assert.equal(await page.isVisible('dialog'),true)
    assert.match(await page.textContent('#zoomDigest'),/^[0-9a-f]{64}$/)
    assert.equal(await page.locator('#photo').getAttribute('src'),await page.locator('#img'+i).getAttribute('src'))
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
    await page.click('#close')
   }
   await page.click('[data-test=空场]')
   if(await page.isEnabled('#invalid')){
    await page.click('#invalid')
    assert.equal(await page.evaluate(()=>['flag0','flag1'].some(id=>document.getElementById(id).textContent==='无效')),true)
   }
   await capture('empty')
   await page.click('#inspect summary')
   await page.click('[data-group="0"]')
   assert.equal(await selected().getAttribute('data-frame'),'0')
   await page.click('.listing summary')
   const stats=await page.evaluate(async n=>{
    const $=id=>document.getElementById(id),all=s=>Array.from(document.querySelectorAll(s))
    const check=(ok,reason)=>{if(!ok)throw new Error(reason)}
    const db=JSON.parse($('data').textContent)
    const table=all('[data-site]'),flags=['未报红标','红标','无效']
    let records=0,pairs=0,frames=0,complete=0,alerts=0,unknown=0,seen=0,read=0,decoded=0
    const pct=x=>x==null?'—':(100*x).toFixed(2)+'%'
    check(new Set(table.map(b=>b.dataset.site)).size===n,'site count')
    check(getComputedStyle($('site')).color!==getComputedStyle($('site')).backgroundColor,'selector contrast')
    for(const filter of all('[data-filter]')){
     filter.click()
     for(const b of table){
      const a=Object.values(db.sites[b.dataset.site].runs)
      const match=a.some(r=>filter.dataset.filter==='open'?!r.complete:r.alerts[1]>0)
      check(b.hidden===!(filter.dataset.filter==='all'||match),'filter')
     }
    }
    document.querySelector('[data-filter=all]').click()
    for(const site of table){
     const id=site.dataset.site
     site.click()
     check($('site').value===id&&$('title').textContent.includes(id),'site switch '+id)
     for(const button of all('[data-test]')){
      const test=button.dataset.test,t=db.sites[id].runs[test]
      check(button.disabled===!t,'task coverage')
      if(!t)continue
      records++;pairs+=t.pairs;complete+=t.complete
      button.click()
      check(button.getAttribute('aria-pressed')==='true','trial')
      check($('result').textContent===(t.complete?'流程完成':'未完成'),'complete')
      check($('route').points.length===t.path.length,'path')
      check($('evidenceList').textContent.includes(t.trace)&&$('evidenceList').textContent.includes(db.source),'trace hash')
      check($('changes').rows.length===2,'change table')
      for(const i of [0,1]){
       const cols=$('changes').rows[i].cells
       for(const [j,k] of ['old_change','change','tail_change'].entries())
        check(cols[j+1].textContent===pct(t[k]?.[i]),k)
       check(cols[4].textContent===String(t.alerts[i]),'alert count')
       check(cols[5].textContent===String(t.invalid?.[i]??'—'),'invalid count')
      }
      check($('frameBar').children.length===t.frames.length,'frame count')
      for(const [j,f] of t.frames.entries()){
       $('frameBar').children[j].click()
       frames++
       const row=$('samples').rows[j]
       check(row.classList.contains('current')&&row.cells[2].textContent===f.flags.join(' / '),'keyframe row')
       check(row.cells[3].textContent===(f.seen_t==null?'—':(f.seen_t/1000).toFixed(1)),'readout table')
       check($('stamp').textContent===f.t+' ms','pair slot')
       check($('ready').textContent===(f.ready==null?'—':Number(f.ready.toFixed(2))+' ms'),'delivery')
       check($('exp0').textContent===f.t+' ms'&&$('exp1').textContent===(f.t-4)+' ms','exposure')
       check($('permit').textContent===(f.permit==null?'许可未记录':f.permit?'允许执行':'未许可'),'permit')
       for(const [k,id] of ['vx','vy','w'].entries())check($(id).textContent===(f.cmd?f.cmd[k].toFixed(3):'—'),'command')
       check($('velocity').textContent===(f.speed==null?'—':f.speed.toFixed(3)+' m/s'),'speed')
       if(f.pose)check(!$('robot').getAttribute('transform').includes('NaN'),'pose')
       for(const i of [0,1]){
        const im=$('img'+i)
        check(im.src==='data:image/png;base64,'+db.images[f.shots[i]],'frame source')
        check($('flag'+i).textContent===flags[f.flags[i]],'vote')
        check($('evidenceList').textContent.includes(f.shots[i]),'frame digest')
        if(f.flags[i]===1)alerts++
        if(f.flags[i]===2)unknown++
       }
       if(widthCheck()||j===0){
        await Promise.all([$('img0').decode(),$('img1').decode()])
        check([0,1].every(k=>$('img'+k).naturalWidth===96&&$('img'+k).naturalHeight===54),'pixels')
        decoded+=2
       }
       if(!$('jumpRead').hidden){
        $('jumpRead').click();read++
        check($('seen').textContent.includes(f.t+' ms'),'read jump')
        $('frameBar').children[j].click()
       }
       if(f.seen_t!=null){
        check($('seen').textContent.includes(f.seen_t+' ms'),'control clock')
        if(!$('jumpSeen').hidden){
         $('jumpSeen').click();seen++
         check($('stamp').textContent===f.seen_t+' ms','control jump')
        }
       }
      }
      check(document.documentElement.scrollWidth<=innerWidth,'width '+id+' '+test)
     }
    }
    function widthCheck(){return innerWidth===1440}
    check($('done').textContent===complete+'/'+records,'totals')
    check($('pairs').textContent===pairs.toLocaleString('en-US'),'total pairs')
    return {records,complete,pairs,frames,alerts,unknown,seen,read,decoded}
   },n)
   assert.equal(stats.records,n*3);assert(stats.seen>=stats.read && stats.read>0)
   assert.deepEqual(errors,[])
   console.log(width,JSON.stringify(stats))
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
