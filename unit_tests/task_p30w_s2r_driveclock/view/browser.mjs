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
  await page.goto(pathToFileURL(process.argv[2]).href)
  assert.equal(await page.locator('tbody tr').count(),32)
  assert.equal(await page.locator('#plots article').count(),3)
  assert.match(await page.locator('#summary').innerText(),/94\s*\/\s*128/)
  assert.match(await page.locator('#summary').innerText(),/6\.06\s*→\s*0\.50/)
  assert.ok(await page.locator('#plots').evaluate(e=>e.clientHeight<540))
  const clip=page.getByLabel('实录片段')
  const axis=page.getByLabel('轮位')
  await clip.selectOption({label:'左转_001'})
  assert.equal(await page.locator('tbody tr').count(),4)
  assert.match(await page.locator('#plots article').last().innerText(),/6\.60\s*→\s*0\.50/)
  await axis.selectOption('FL')
  assert.equal(await page.locator('tbody tr').count(),1)
  const mode=page.getByLabel('明细项目')
  await mode.selectOption('motion')
  const row=page.locator('tbody tr').first()
  assert.match(await row.innerText(),/0\.00\s+8\.00\s+\+8\.00/)
  await mode.selectOption('target')
  assert.match(await row.innerText(),/30\.00\s+—\s+—/)
  assert.match(await page.locator('#plots article').nth(1).innerText(),/0\s*\/\s*1/)
  const measure=page.getByLabel('分布')
  await measure.selectOption('error')
  const charts=page.locator('#plots article')
  assert.match(await charts.first().innerText(),/差值 1\s*8\.00/)
  assert.match(await charts.nth(1).innerText(),/差值 0\s*—/)
  assert.match(await charts.last().innerText(),/立即 1\s*12\.00/)
  await page.setViewportSize({width:375,height:812})
  await clip.selectOption({label:'左转_002'})
  await mode.selectOption('motion')
  assert.match(await row.innerText(),/11\.00\s+9\.00\s+−2\.00/)
  assert.match(await charts.first().innerText(),/差值 1\s*−2\.00/)
  await measure.selectOption('time')
  assert.match(await charts.first().innerText(),/实机 1\s*11\.00/)
  await mode.selectOption('response')
  assert.match(await row.innerText(),/9\.00\s+3\.00\s+8\.50/)
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),375)
  await page.getByRole('button',{name:'重置'}).click()
  assert.equal(await page.locator('tbody tr').count(),32)
  assert.deepEqual(errors,[])
  console.log('Chromium',browser.version(),'offline 1366 × 850 and 375 × 812 OK')
} finally { await browser.close() }
