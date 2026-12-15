const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const path = require('node:path')
const {chromium} = require(process.env.PW || '~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async () => {
  const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
  try {
    for(const width of [1440,390,1024,768,320]){
      const page=await browser.newPage({viewport:{width,height:width<480?844:900},offline:true,reducedMotion:'reduce'})
      page.setDefaultTimeout(3000)
      const issues=[]
      page.on('pageerror',err=>issues.push(err.message))
      page.on('request',req=>{if(!req.url().startsWith('file:'))issues.push(req.url())})
      await page.goto(pathToFileURL(process.argv[2]).href)
      if(process.argv[3] && [1440,390].includes(width))await page.screenshot({path:path.join(process.argv[3],width+'.png'),fullPage:true})
      assert.equal(await page.locator('#pending').textContent(),'U801-pivot:P30W:1:0:15')
      await page.click('#prev')
      assert.equal(await page.locator('#site').inputValue(),'U832')
      await page.click('#next')
      assert.equal(await page.locator('#site').inputValue(),'U801')
      await page.click('[data-site=U815]')
      assert.equal(await page.evaluate(()=>document.activeElement.id),'site')
      await page.selectOption('#site','U832')
      await page.click('[data-phase=home]')
      await page.click('[data-delay="200"]')
      await page.click('[data-row="5"]')
      await page.keyboard.press('Tab')
      await page.keyboard.press('Enter')
      assert.equal(await page.locator('[data-row="6"]').getAttribute('aria-pressed'),'true')
      await page.click('summary')
      const count=await page.evaluate(()=>{
        const $=(s)=>document.querySelector(s)
        const all=JSON.parse($('#data').textContent)
        const checkLayout=()=>{
          if(document.documentElement.scrollWidth>innerWidth)throw Error('page overflow '+innerWidth)
          for(const node of document.querySelectorAll('.entry,.cols,.pills,.family,.box,.stat,.note,#details,.mapinfo,.clock,details')){
            if(node.scrollWidth>node.clientWidth+1)throw Error('overflow '+innerWidth+' '+node.outerHTML.slice(0,110))
          }
        }
        let count=0
        for(const [site,s] of Object.entries(all)){
          $('[data-site="'+site+'"]').click()
          if($('#family').textContent!==s.family || $('#map').querySelectorAll('circle').length!==5 || $('#site').value!==site) throw Error('map '+site)
          for(const phase of ['outbound','pivot','home']){
            $('[data-phase="'+phase+'"]').click()
            for(const delay of [200,6000]){
              $('[data-delay="'+delay+'"]').click()
              const r=s.runs[phase+delay]
              const [dot,...stations]=document.querySelectorAll('#map circle')
              if(stations.some(o=>Math.hypot(o.cx.baseVal.value-dot.cx.baseVal.value,o.cy.baseVal.value-dot.cy.baseVal.value)<90))throw Error('marker collision '+site+phase)
              if($('#pending').textContent!==r.pending || $('#stop').textContent!==r.stop+' ms' || !$('#trace').textContent.endsWith(r.trace))throw Error('wrong state '+r.trace)
              for(let j=0;j<6;j++){
                const e=r.ticks[j],btn=$('#rows').children[j];btn.click()
                const got=[...btn.children].map(a=>a.textContent)
                const want=['0'+(j+1),String(e.ms),e.ms===delay?'刚重连':e.ms<delay?'断线':'已连接',e.ms>=r.stop?'停稳':'未停稳',r.pending.split(':').at(-1)]
                if(got.join()!=want.join()||!$('#ledger').textContent.endsWith(e.ledger)||btn.getAttribute('aria-pressed')!=='true')throw Error(got+' '+want)
                count++
              }
              if(site==='U801'||site==='U832')checkLayout()
            }
          }
        }
        return count
      })
      assert.equal(count,1152)
      assert.deepEqual(issues,[])
      console.log('PASS',width,count,'states, no page errors or external requests')
      await page.close()
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
