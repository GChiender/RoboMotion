const assert=require('node:assert/strict'),fs=require('node:fs'),{pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  const root=process.argv[2],obj=JSON.parse(fs.readFileSync(root+'/试验/核验/足迹.json','utf8'))
  for(const width of [1440,390,1024,768,320]){
   let errors=[]
   const page=await browser.newPage({viewport:{width,height:930},offline:true})
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,100))})
   await page.goto(pathToFileURL(root+'/陌生地图.html').href)
   if([1440,390].includes(width))await page.screenshot({path:root+'/preview'+width+'.png',fullPage:true})
   const status=await page.evaluate(obj=>{
    let n=0,passed=0,err=[]
    for(let map of obj.maps)for(let [g,r] of Object.entries(map.events)){
      let sel=document.getElementById('choice')
      sel.value=map.id;sel.dispatchEvent(new Event('change'));document.querySelector('[data-key="'+g+'"]').click()
      let v=id=>document.getElementById(id)
      if(!v('title').textContent.includes(map.id)||v('slider').max!=r.path.length-1||
        document.querySelectorAll('polyline').length!==1+Number(!!r.alternate)||v('state').textContent==='通过'!==!!r.passed||
        document.documentElement.scrollWidth>innerWidth+1 || !v('digest').textContent.includes(r.hash.slice(0,16)))err.push([map.id,g])
      n++;passed+=r.passed
      v('slider').value=0;v('slider').dispatchEvent(new Event('input'))
      if(!v('stamp').textContent.startsWith('0.0'))err.push('seek')
    }
    return {n,passed,err}
   },obj)
   assert.deepEqual(status,{n:96,passed:93,err:[]});assert.deepEqual(errors,[])
   await page.locator('#play').click()
   await page.waitForFunction(()=>Number(document.getElementById('slider').value)>1)
   await page.locator('#play').click()
   console.log(width,'MATCH 96 + 3');await page.close()
  }
 }finally{await browser.close()}
})()
