const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const path = require('node:path')
const {chromium} = require(process.env.PW || '~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async () => {
  const browser = await chromium.launch({headless:true, args:['--disable-background-networking']})
  try {
    for (const width of [1440, 1024, 768, 390, 320]) {
      const page = await browser.newPage({viewport:{width,height:width<480?844:900}, offline:true})
      page.setDefaultTimeout(1800)
      const bad = []
      page.on('pageerror',err=>bad.push(err.message))
      page.on('request',r=>{if(!r.url().startsWith('file:'))bad.push(r.url())})
      await page.goto(pathToFileURL(process.argv[2]).href)
      if (process.argv[3] && [1440,390].includes(width)) await page.screenshot({path:path.join(process.argv[3],width+'.png'),fullPage:true})
      assert.equal(await page.locator('#value').textContent(),'+2.373°')
      await page.click('[data-mask="0"]')
      assert.equal(await page.locator('#value').textContent(),'+1.233°')
      await page.click('[data-bit="0"]')
      assert.equal(await page.locator('#value').textContent(),'+2.005°')
      await page.click('[data-event="CR2"]')
      await page.click('[data-lead="100"]')
      await page.click('[data-stage="first"]')
      assert.equal(await page.locator('#imu').textContent(),'未引入')
      await page.click('summary')
      const result = await page.evaluate(() => {
        const $=s=>document.querySelector(s)
        const d=JSON.parse($('#data').textContent)
        const n=s=>parseFloat($(s).textContent.replace('−','-'))
        const check=(s,e)=>{if(!(Math.abs(n(s)-e)<0.000501))throw Error(s+' '+n(s)+' / '+e)}
        let cases=0
        for (const [key, stages] of Object.entries(d.matrix)) {
          const [event,lead]=key.split('/')
          $('[data-event="'+event+'"]').click()
          $('[data-lead="'+lead+'"]').click()
          for (const [stage, rec] of Object.entries(stages)) {
            $('[data-stage="'+stage+'"]').click()
            $('[data-mask="0"]').click()
            if (stage==='total' && d.imu[event]!==undefined) check('#imu',d.imu[event])
            else if ($('#imu').textContent!=='未引入') throw Error('unsupported imu')
            let prev=0
            for(let j=0;j<32;j++){
              const mask=j^(j>>1)
              if(j) $('[data-bit="'+Math.log2(mask^prev)+'"]').click()
              prev=mask
              check('#value',rec.v[mask])
              check('#delta',rec.v[mask]-rec.v[0])
              rec.effects.forEach(([c,l,h],i)=>{
                const bit=1<<i
                check('#phi'+i,c)
                check('#lo'+i,l)
                check('#hi'+i,h)
                check('#margin'+i,rec.v[mask|bit]-rec.v[mask&~bit])
              })
              cases++
            }
            if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow '+innerWidth)
          }
        }
        return cases
      })
      assert.equal(result,1536)
      assert.deepEqual(bad,[])
      console.log('PASS',width,result,'states, no page errors or external requests')
      await page.close()
    }
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
