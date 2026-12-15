import { readFileSync } from 'node:fs'
const readRows=path=>readFileSync(new URL(path,import.meta.url),'utf8').trim().split(/\r?\n/).slice(1).map(row=>row.split(','))
const scores=readRows('../main/整段/双摄.csv')
const optical=readRows('../sight/正式/同帧.csv')
const clips=['原地左旋_001','原地右旋_001','D7','D8','D9','D10']
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import assert from 'node:assert/strict'
const home = process.env.HOME
const require = createRequire(import.meta.url)
const {chromium} = require(process.env.PLAYWRIGHT_CORE ?? require.resolve('playwright-core', {
  paths: [new URL('../../../Tools/robodog_lab/web',import.meta.url).pathname,
          home+'/Workspace/RoboDog/Tools/robodog_lab/web',
          home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const browser = await chromium.launch({
  executablePath: process.env.ROBODOG_CHROMIUM ?? home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
  args: ['--disable-background-networking', '--disable-dev-shm-usage']
})
try {
  const page = await browser.newPage({offline:true,viewport:{width:1366,height:850}})
  const errors = []
  page.on('pageerror', e=>errors.push(String(e)))
  page.on('request', r=>{if(!r.url().startsWith('file:')) errors.push(r.url())})
  page.setDefaultTimeout(2500)
  await page.goto(pathToFileURL(process.argv[2]).href);
  await page.screenshot({path:process.argv[3]+'/desktop.png',fullPage:true})
  assert.equal(await page.locator('#selector button').count(),6)
  const counts=[34,34,38,38,103,102,105,105,101,101,101,101]
  for(let i=0;i<12;i++){
    await page.locator('#selector button').nth(Math.floor(i/2)).evaluate(b=>b.click())
    await page.locator('#cams button').nth(i%2).evaluate(b=>b.click())
    assert.equal(+(await page.locator('#slider').getAttribute('max')),counts[i]-1)
    const belongs=r=>r[0]===clips[Math.floor(i/2)]&&r[1]==='video'+(i%2)*2
    const group=optical.filter(belongs)
    const rows=scores.filter(belongs)
    assert.equal(rows.length,3)
    const expected=[[0,0],[4,0],[4,1]].flatMap(([lag,tau])=>{
      const r=rows.find(q=>Number(q[7])===lag&&Number(q[8])===tau)
      return [5,4,3].map(k=>Number(r[k]).toFixed(5))
    })
    assert.deepEqual(await page.locator('#metrics td:not(:first-child)').allTextContents(),expected)
    assert.doesNotMatch(await page.locator('body').innerText(), /NaN|undefined|Infinity/)
    assert.equal(await page.locator('#hashes code').count(),2)
    for(let j=0;j<3;j++){
      await page.locator('#axis button').nth(j).evaluate(b=>b.click())
      await page.locator('#worst').evaluate(b=>b.click())
      const delta=r=>Math.abs(Number(r[11+j])-Number(r[14+j]))
      const target=group.reduce((x,y)=>delta(y)>delta(x)?y:x)
      assert.equal(await page.locator('#meta').innerText(),'#'+target[4]+' → #'+target[5])
      assert.ok((await page.locator('#turn').innerText()).includes('XYZ'[j]))
    }
    await page.locator('#slider').evaluate(b=>{b.value=0;b.dispatchEvent(new Event('input'))})
    assert.ok(await page.isDisabled('#prev'))
    await page.locator('#next').evaluate(b=>b.click())
    assert.equal(await page.locator('#slider').inputValue(),'1')
    await page.locator('#plot').click()
    assert.ok(Number(await page.locator('#slider').inputValue())>5)
  }
  await page.setViewportSize({width:360,height:800})
  await page.screenshot({path:process.argv[3]+'/mobile.png',fullPage:true})
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=360))
  assert.deepEqual(errors,[])
  console.log('PASS Chromium offline, 12 views, 36 axis selections and 36 simulation scores, 1366 px and 360 px')
}finally{await browser.close()}
