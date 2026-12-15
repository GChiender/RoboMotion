const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const path = require('node:path')
const {chromium} = require(process.env.PW || '~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async () => {
  const browser = await chromium.launch({headless:true,args:['--disable-background-networking']})
  try {
    for (const width of [1440,390,1024,768,320]){
      const page = await browser.newPage({viewport:{width,height:width<480?844:900},offline:true,reducedMotion:'reduce'})
      page.setDefaultTimeout(2500)
      const bad=[]
      page.on('pageerror',err=>bad.push(err.message))
      page.on('request',r=>{if(!r.url().startsWith('file:'))bad.push(r.url())})
      await page.goto(pathToFileURL(process.argv[2]).href)
      if(process.argv[3] && [1440,390].includes(width))await page.screenshot({path:path.join(process.argv[3],width+'.png'),fullPage:true})
      assert.equal(await page.locator('#value').textContent(),'98.4%')
      await page.click('[data-kind="leg"]')
      assert.equal(await page.locator('#value').textContent(),'57.8%')
      await page.click('aside [data-event="D1L"]')
      assert.match(await page.locator('#frames').textContent(), /354/)
      await page.click('[data-kind="gyro"]')
      assert.match(await page.locator('#cadence').textContent(),/不一致/)
      await page.click('summary')
      await page.selectOption('#trial','3')
      const count=await page.evaluate(()=>{
        const $=s=>document.querySelector(s)
        const data=JSON.parse($('#data').textContent)
        let count=0
        for(const [k,group] of Object.entries(data)){
          $('[data-kind="'+k+'"]').click()
          for(const [e,rows] of Object.entries(group)){
            $('nav [data-event="'+e+'"]').click()
            for(let j=1;j<27;j++){
              $('#trial').value=String(j)
              $('#trial').dispatchEvent(new Event('change'))
              const x=rows[0],y=rows[j],m=y.mse-x.mse,p=y.parts[0]-x.parts[0]
              const expected=m>0&&p>0&&p/m<=1.5&&k!=='gyro'?(100*p/m).toFixed(1)+'%':((y.rmse>=x.rmse?'+':'')+(y.rmse-x.rmse).toFixed(5)).replace('-','−')
              if($('#value').textContent!==expected||!$('#frames').textContent.includes(y.n+' 帧')||$('#rows').children.length!==y.axes.length)throw Error('display '+k+e+j)
              for(const btn of document.querySelectorAll('#peaks button')){
                const row=group[btn.dataset.event]
                const got=[...btn.querySelectorAll('span')].map(x=>x.textContent).join(' ')
                const target=[row[0].real,row[0].hz,row[j].hz].map(h=>h.toFixed(3)).join(' ')
                if(got!==target)throw Error(got+' expected '+target)
              }
              if(j===15||j===1||j===26){
                if(document.documentElement.scrollWidth>innerWidth)throw Error('page overflow '+innerWidth+' '+k+e+j)
                for(const a of document.querySelectorAll('.line,.score,.choose-top,#rows tr'))if(a.scrollWidth>a.clientWidth+1)throw Error('overflow '+innerWidth+' '+k+e+j+' '+a.outerHTML.slice(0,110))
              }
              count++
            }
          }
        }
        return count
      })
      assert.equal(count,390)
      assert.deepEqual(bad,[])
      console.log('PASS',width,count,'states, no page errors or external requests')
      await page.close()
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
