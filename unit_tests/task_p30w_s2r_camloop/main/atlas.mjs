import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { mkdirSync } from 'node:fs'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
  paths:[new URL('../../../Tools/robodog_lab/web',import.meta.url).pathname,
         home+'/Workspace/RoboDog/Tools/robodog_lab/web',
         home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [file,dir,mode]=process.argv.slice(2)
const fixture=mode==='fixture'
const size=fixture?2:32
mkdirSync(dir,{recursive:true})
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try{
 const page=await browser.newPage({offline:true,viewport:{width:1366,height:910}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto(pathToFileURL(file).href)
 const verify=async()=>{
   const [s,l,n,w]=await page.evaluate(()=>[document.querySelector('#site').value,document.querySelector('#status').textContent,document.images.length,document.documentElement.scrollWidth-innerWidth])
   assert.match(s,/^V7/);assert.equal(n,l=='已返航'?3:0);assert.equal(w,0)
 }
 await verify()
 await page.screenshot({path:dir+'/1366.png',fullPage:true})
 for(const p of ['native','edge20','edge10']){
  await page.locator('[data-id='+p+']').click()
  for(let id=701;id<=732;id++){
    await page.selectOption('#site','V'+id)
    await verify()
    assert.equal(await page.locator('#status').textContent(),p=='edge10'?'已返航':'已锁止待复核')
  }
 }
 await page.selectOption('#site','V701')
 await page.locator('#chart').click()
 assert.match(await page.locator('#note').textContent(),/保留复核/)
 assert.equal(await page.evaluate(()=>[...document.images].every(x=>x.naturalWidth>0)),true)
 await page.setViewportSize({width:390,height:844});await verify()
 await page.screenshot({path:dir+'/390.png',fullPage:true})
 await page.locator('[data-id=edge20]').click()
 await page.selectOption('#site','V712')
 assert.match(await page.locator('#scores').textContent(),/320/)
 await page.setViewportSize({width:320,height:731});await verify()
 assert.deepEqual(errors,[])
 console.log('PASS 96 · 1366 / 390 / 320')
}finally{await browser.close()}
