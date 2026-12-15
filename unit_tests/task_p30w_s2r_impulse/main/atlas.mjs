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
  page.on('request', r=>{if(!r.url().startsWith('file:')&&!r.url().startsWith('data:')) errors.push(r.url())})
  await page.goto(pathToFileURL(process.argv[2]).href)
  assert.equal(await page.locator('#list button').count(),32)
  assert.equal(await page.locator('#status').innerText(),'待复核')
  await page.screenshot({path:process.argv[3]+'/desktop.png',fullPage:true})
  for(let j=0;j<32;j++){
    await page.selectOption('#room',String(j))
    assert.equal(await page.locator('#status').innerText(),j===9?'待复核':'三组通过')
    await page.evaluate(()=>Promise.all(Array.from(document.images,img=>img.decode())))
    assert.equal(await page.locator('#photos img').count(),3)
    assert.equal(await page.locator('#matrix img').count(),j===9?9:0)
    assert.equal(await page.locator('#matrix .unknown').count(),j===9?3:0)
    const full=await page.locator('#stamp').textContent()
    for(const b of await page.locator('#photos button').all()){
      await b.evaluate(el=>el.click())
      assert.ok(await b.evaluate(el=>el.classList.contains('active')))
      assert.ok((await b.innerText()).includes(await page.locator('#stamp').innerText()))
      assert.notEqual(full,await page.locator('#stamp').innerText())
    }
    await page.locator('#full').evaluate(el=>el.click())
    assert.equal(full,await page.locator('#stamp').innerText())
  }
  await page.setViewportSize({width:360,height:760})
  await page.click('#next')
  assert.equal(await page.locator('#room').inputValue(),'0')
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=360))
  await page.selectOption('#room','9')
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=360))
  await page.screenshot({path:process.argv[3]+'/mobile.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('PASS 32 maps, 96 station captures, 9 camera views, scrub, 1366 and 360 px')
} finally {await browser.close()}
