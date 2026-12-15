const assert=require('node:assert/strict'),fs=require('node:fs'),{pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const dir=process.argv[2]||__dirname
 const path=dir+'/到站等候.html'
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,820,320]){
   const page=await browser.newPage({viewport:{width,height:970},offline:true})
   const errors=[]
   page.on('pageerror',e=>{console.error(e.message);errors.push(e.message)})
   await page.goto(pathToFileURL(path).href)
   assert.equal(await page.locator('button').count(),32)
   if(!process.argv.includes('--verify')&&[1440,390].includes(width))await page.screenshot({path:dir+'/preview'+width+'.png',fullPage:true})
   const result=await page.evaluate(async()=>{
     let overflow=0,changed=0,empty=0,total=0
     const select=document.getElementById('slot'),slider=document.getElementById('clock')
     for(const b of document.querySelectorAll('button')){
       b.click()
       for (let i=0;i<3;i++){
         select.value=i;select.dispatchEvent(new Event('change'))
         if(!document.getElementById('title').textContent.includes(b.textContent))throw Error('binding '+b.textContent+' '+i+' '+document.getElementById('title').textContent)
         if(document.querySelector('#chart .fail'))changed++
         if(document.getElementById('chart').textContent.includes('未到达'))empty++
         if(document.documentElement.scrollWidth>innerWidth)overflow++
         total++
       }
     }
     let unknown=0
     for(let i=0;i<7;i++){
       slider.value=i;slider.dispatchEvent(new Event('input'))
       for(const im of document.images){await im.decode(); if(im.naturalWidth!==96||im.naturalHeight!==54)throw Error('image')}
       unknown+=[...document.querySelectorAll('figcaption')].filter(el=>el.textContent.includes('未知')).length
     }
     return [total,changed,empty,overflow,unknown]
   })
   assert.deepEqual(result,[96,2,2,0,10])
   assert.deepEqual(errors,[])
   console.log('MATCH',width,...result)
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
