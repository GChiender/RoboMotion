'use strict'

const assert = require('node:assert/strict')
const { mkdir } = require('node:fs/promises')
const { join } = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require(process.env.PW || '~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')

async function checkWidth(browser, url, width, screenshots) {
  const context = await browser.newContext({
    viewport: { width, height: 970 }, offline: true,
    reducedMotion: 'reduce', serviceWorkers: 'block'
  })
  const errors = []
  try {
    const page = await context.newPage()
    page.setDefaultTimeout(6000)
    page.on('pageerror', error => errors.push(error.message))
    page.on('request', request => {
      if (!request.url().startsWith('file:')) errors.push(request.url())
    })
    await page.goto(url)
    await page.evaluate(() => document.fonts.ready.then(() => true))
    assert.deepEqual(errors, [], 'load at ' + width)
    if (screenshots) {
      await page.screenshot({ path: join(screenshots, 'atlas-' + width + '.png'), fullPage: true })
    }
    const counts = await page.evaluate(() => {
      const check = (ok, label) => {
        if (!ok) throw new Error(innerWidth + 'px ' + label)
      }
      const fits = label => {
        const w = document.documentElement.scrollWidth
        check(w <= innerWidth, label + ' horizontal overflow ' + w + 'px')
      }
      const text = id => document.getElementById(id)?.textContent.trim() || ''
      const ids = Array.from(document.querySelectorAll('button[data-site]'), el => el.dataset.site)
      check(ids.length === 40 && new Set(ids).size === 40, 'expected 40 distinct sites')
      fits('initial')
      let u = 0, v = 0, cases = 0, drift = false
      for (const site of ids) {
        check(/^[UV][0-9]+$/.test(site), 'invalid site ' + site)
        const isU = site.startsWith('U')
        if (isU) u++
        else v++
        const button = document.querySelector('button[data-site="' + site + '"]')
        check(button && !button.disabled, site + ' missing or disabled button')
        button.click()
        check(text('site').includes(site), site + ' selection')
        fits(site)
        const choices = document.querySelector('select#case')
        check(choices, site + ' missing select#case')
        const values = Array.from(choices.options, option => option.value)
        check(values.length === (isU ? 3 : 5) && new Set(values).size === values.length,
              site + ' wrong case options ' + JSON.stringify(values))
        for (const value of values) {
          const label = site + '/' + value
          const select = document.querySelector('select#case')
          select.value = value
          select.dispatchEvent(new Event('change', { bubbles: true }))
          check(text('site').includes(site) && document.querySelector('select#case').value === value,
                label + ' changed selection')
          check(/[0-9a-f]{12,}/.test(text('digest')), label + ' missing trace digest')
          const result = text('result')
          check(result.length > 0, label + ' empty result')
          check(Array.from(document.querySelectorAll('svg#map polyline'))
            .some(line => line.getAttribute('points')?.trim()), label + ' missing route polyline')
          if (site === 'U808' && value === 'clear') {
            check(result.includes('漂移'), label + ' expected 漂移, received ' + result)
            drift = true
          }
          fits(label)
          cases++
        }
      }
      check(drift, 'U808/clear missing')
      return { u, v, cases, drift }
    })
    assert.deepEqual(counts, { u: 32, v: 8, cases: 136, drift: true })
    assert.deepEqual(errors, [], 'page errors or external requests at ' + width)
    console.log(width, counts)
  } finally {
    await context.close()
  }
}

async function main() {
  const [, , html, screenshots] = process.argv
  assert.ok(html, 'Usage: node atlas_check.cjs <html> [screenshot-directory]')
  if (screenshots) await mkdir(screenshots, { recursive: true })
  const browser = await chromium.launch({ headless: true, args: ['--disable-background-networking'] })
  try {
    for (const width of [1440, 390, 320]) {
      await checkWidth(browser, pathToFileURL(html).href, width, screenshots)
    }
  } finally {
    await browser.close()
  }
}

main().catch(error => { console.error(error); process.exitCode = 1 })
