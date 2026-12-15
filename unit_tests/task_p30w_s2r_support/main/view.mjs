import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { mkdirSync } from 'node:fs'
import { resolve, join } from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
  paths:[new URL('../../../Tools/robodog_lab/web',import.meta.url).pathname,
         home+'/Workspace/RoboDog/Tools/robodog_lab/web',
         home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out]=process.argv.slice(2)
assert.ok(html && out,'node view.mjs /abs/信号对照.html /abs/preview')
mkdirSync(out,{recursive:true})
const file=resolve(html), href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try {
 const page=await browser.newPage({offline:true,viewport:{width:1280,height:990}})
 const errors=[];page.on('pageerror',err=>errors.push(err.message))
 page.on('request',r=>{if (r.url()!=href)errors.push(r.url())})
 await page.goto(href)
 const x=sel=>page.locator(sel).innerText()
 assert.equal(await x('#peak'),'19.96°')
 assert.equal(await x('#matches'),'201 / 201')
 await page.screenshot({path:join(out,'总览.png'),fullPage:true})
 await page.locator('#inputs button').nth(1).click()
 assert.equal(await x('#peak'),'2.14°')
 await page.locator('#bars button').nth(1).click()
 assert.equal(await x('#peak'),'3.01°')
 await page.selectOption('#clip','D7')
 assert.equal(await x('#peak'),'3.57°')
 await page.click('#record')
 assert.equal(await x('#peak'),'78.19°')
 await page.click('#sim')
 assert.equal(await x('#peak'),'1.38°')
 await page.selectOption('#clip','C184修正')
 await page.click('#record')
 assert.equal(await x('#matches'),'196 / 200')
 assert.equal(await x('#peak'),'84.92°')
 await page.setViewportSize({width:375,height:800})
 await page.screenshot({path:join(out,'窄屏.png'),fullPage:true})
 for(const key of ['D9','D7','C184','C184修正']){
   await page.selectOption('#clip',key)
   assert.ok(await page.evaluate(()=>document.body.scrollWidth<=window.innerWidth))
   const distinct=await page.evaluate(()=>{
     const out=new Set()
     for(let i=0;i<64;i++){
       render(i)
       const buttons=[...document.querySelectorAll('nav button[aria-pressed=true]')]
       if(buttons.length!==i.toString(2).replaceAll('0','').length)throw Error(i)
       out.add(document.getElementById('count').textContent)
     }
     return out.size
   })
   assert.equal(distinct,64)
 }
 assert.deepEqual(errors,[])
 console.log('PASS 256 variants, 4 panels, 2 viewport sizes, offline')
}finally{await browser.close()}
