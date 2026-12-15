const assert=require('node:assert/strict')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const {chromium}=require(process.env.PW||'~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const b=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
   for(const width of [1440,390,1024,768,320]){
    const page=await b.newPage({viewport:{width,height:900},offline:true,reducedMotion:'reduce'})
    page.setDefaultTimeout(3500)
    const errors=[]
    page.on('pageerror',e=>errors.push(e.message))
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
    await page.goto(pathToFileURL(process.argv[2]).href)
    assert.equal(await page.locator('#sites button').count(),32)
    if(process.argv[3]&&[1440,390].includes(width))await page.screenshot({path:path.join(process.argv[3],width+'.png'),fullPage:true})
    assert.equal(await page.locator('#time').textContent(),'8.704 s')
    await page.click('#prev');assert.equal(await page.locator('#site').inputValue(),'U832')
    await page.click('#next');assert.equal(await page.locator('#site').inputValue(),'U801')
    await page.click('[data-kind="1"]')
    assert.equal(await page.locator('#verdict').textContent(),'待复核')
    await page.getByRole('button',{name:'首次横穿',exact:true}).click()
    assert.equal(await page.locator('#time').textContent(),'8.104 s')
    await page.getByRole('button',{name:'返回横穿',exact:true}).click()
    assert.equal(await page.locator('#time').textContent(),'10.644 s')
    await page.focus('#seek');await page.keyboard.press('ArrowRight')
    assert.equal(await page.locator('#time').textContent(),'10.645 s')
    await page.click('#play');await page.waitForFunction(()=>Number(document.getElementById('seek').value)>10665)
    await page.click('#play');assert.equal(await page.locator('#play').textContent(),'播放')
    await page.click('[data-kind="2"]')
    assert.match(await page.locator('#phase').textContent(),/空场/)
    await page.click('#zoom');await page.focus('#seek');await page.keyboard.press('End')
    assert.equal(await page.locator('#seek').inputValue(),await page.locator('#seek').getAttribute('max'))
    await page.click('#skip');assert.equal(await page.locator('#verdict').textContent(),'待复核')
    await page.click('summary')
    const result=await page.evaluate(()=>{
     const $=id=>document.getElementById(id)
     const records=JSON.parse($('evidence').textContent)
     let n=0,pass=0,complete=0
     for(const [site,map] of Object.entries(records)){
      document.querySelector('[data-id="'+site+'"]').click()
      for(const [i,run] of map.cases.entries()){
       document.querySelector('[data-kind="'+i+'"]').click()
       const fail=reason=>{throw Error(site+'/'+i+' '+reason)}
       if(!$('title').textContent.includes(site)||!$('fingerprint').textContent.includes(run.trace))fail('mismatch')
       if(($('verdict').textContent==='本项通过')!==Boolean(run.audit.passed))fail('verdict')
       if($('sites').querySelector('[aria-pressed=true]').dataset.id!==site)fail('selector')
       if(atob(run.poses).length!==6*run.num)fail('size')
       if(document.documentElement.scrollWidth>innerWidth)fail('overflow')
       const end=$('jumps').lastElementChild
       end.click()
       if(Number($('seek').value)!==run.end||!$('details').textContent.includes(run.num+' 个位置点'))fail('end')
       n++;pass+=run.audit.passed;complete+=Number(run.complete)
      }
     }
     return {n,pass,complete}
    })
    assert.equal(result.n,96)
    assert.deepEqual(errors,[])
    console.log(width,result)
    await page.close()
   }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
