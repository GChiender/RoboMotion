const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const {chromium}=require(process.env.PW||'~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
  const b=await chromium.launch({headless:true,args:['--disable-background-networking']})
  try{
    for(const width of [1440,390,1024,768,320]){
      const page=await b.newPage({viewport:{width,height:910},offline:true,reducedMotion:'reduce'})
      page.setDefaultTimeout(5000)
      const errors=[]
      page.on('pageerror',e=>errors.push(e.message))
      page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
      await page.goto(pathToFileURL(process.argv[2]).href)
      assert.deepEqual(errors,[])
      const count=Number(process.argv[3]||32)
      assert.equal(await page.locator('#sites button').count(),count)
      assert.equal(await page.locator('#time').textContent(),'8.704 s')
      await page.click('#prev');await page.click('#next')
      assert.equal(await page.locator('#site').inputValue(),'U801')
      await page.click('#detail')
      assert.equal(await page.getAttribute('#detail','aria-pressed'),'true')
      for(const name of ['old','new','both']){
        const target='[data-layer="'+name+'"]'
        await page.click(target)
        assert.equal(await page.getAttribute(target,'aria-pressed'),'true')
      }
      await page.click('#changed')
      assert.match(await page.textContent('#outcome'),/转通过|转未过/)
      await page.click('[data-kind="1"]')
      await page.getByRole('button',{name:'首次横穿',exact:true}).click()
      assert.equal(await page.locator('#time').textContent(),'8.104 s')
      await page.getByRole('button',{name:'返回横穿',exact:true}).click()
      await page.focus('#seek');await page.keyboard.press('ArrowRight')
      assert.equal(await page.locator('#time').textContent(),'10.645 s')
      await page.click('#play');await page.waitForFunction(()=>Number(document.getElementById('seek').value)>10665)
      await page.click('#play');assert.equal(await page.locator('#play').textContent(),'播放')
      await page.click('[data-kind="2"]')
      assert.match(await page.locator('#phase').textContent(),/空场/)
      await page.click('#zoom');await page.focus('#seek');await page.keyboard.press('End')
      assert.equal(await page.locator('#seek').inputValue(),await page.locator('#seek').getAttribute('max'))
      await page.click('summary')
      const result=await page.evaluate(()=>{
        const el=id=>document.getElementById(id)
        const records=JSON.parse(el('evidence').textContent)
        let n=0,after=0,before=0,changed=0
        for(const [site,map] of Object.entries(records)){
          document.querySelector('[data-id="'+site+'"]').click()
          for(const [i,run] of map.cases.entries()){
            document.querySelector('[data-kind="'+i+'"]').click()
            const fail=why=>{throw Error(site+'/'+i+' '+why)}
            if(!el('title').textContent.includes(site))fail('site')
            if(document.documentElement.scrollWidth>innerWidth)fail('overflow')
            for(const [j,v] of [run,run.old].entries()){
              if(!el('fingerprint').textContent.includes(v.trace))fail('trace')
              if((el('pairs').rows[j].cells[5].textContent==='通过')!==Boolean(v.audit.passed))fail('verdict')
              if(atob(v.poses).length!==6*v.num)fail('pose count')
              const label=j?'旧版终点':'新版终点'
              Array.from(el('jumps').children).find(b=>b.textContent===label).click()
              if(Number(el('seek').value)!==v.end)fail('end')
              if(Number(el('seek').max)!==Math.max(run.end,run.old.end))fail('max')
            }
            ++n;after+=run.audit.passed;before+=run.old.audit.passed
            changed+=Number(run.audit.passed!==run.old.audit.passed)
          }
        }
        return {n,before,after,changed}
      })
      assert.equal(result.n,3*count)
      assert.deepEqual(errors,[])
      console.log(width,result)
      await page.close()
    }
  }finally{await b.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
