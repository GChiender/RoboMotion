const assert=require('node:assert/strict'),fs=require('node:fs'),{pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for (const width of [1440,390,320]){
   const page=await browser.newPage({viewport:{width,height:910},offline:true})
   const errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,60))})
   await page.goto(pathToFileURL(__dirname+'/环境目录.html').href)
   const hits=async count=>{
    assert.equal(await page.locator('details').count(),count)
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
   }
   await hits(500)
   await page.selectOption('#scope','past');await hits(468)
   await page.selectOption('#scope','current');await hits(32)
   await page.selectOption('#family','双立柜');await hits(4)
   await page.fill('#find','k601');await hits(1)
   await page.click('summary')
   await page.waitForSelector('details code',{timeout:3000})
   assert((await page.locator('code').first().innerText()).endsWith('demo-route K601'))
   await hits(1)
   if(width===390&&!process.argv.includes('--verify'))await page.screenshot({path:__dirname+'/preview-registry.png'})
   await page.fill('#find','K708');await hits(0)
   await page.click('button')
   await page.waitForSelector('details');await hits(500)
   await page.click('a');await page.waitForSelector('#site');assert(page.url().endsWith('.html'))
   assert.deepEqual(errors,[])
   await page.close()
   console.log('MATCH registry',width,500,468,32,4,1,0)
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
