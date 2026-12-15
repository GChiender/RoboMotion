const assert=require('node:assert/strict'),fs=require('node:fs'),{pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const dir=process.argv[2]||__dirname
 const source=JSON.parse(fs.readFileSync(dir+'/复核/路线.json'))
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,820,320]){
   const page=await browser.newPage({viewport:{width,height:930},offline:true})
   const errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,60))})
   await page.goto(pathToFileURL(dir+'/逐站复核.html').href)
   if([1440,390].includes(width)&&!process.env.NO_SCREENSHOT&&!process.argv.includes('--verify'))
     await page.screenshot({path:dir+'/preview'+width+'.png',fullPage:true})
   const count=await page.evaluate(rows=>{
    const get=id=>document.getElementById(id)
    function set(id,val,type='change'){get(id).value=val;get(id).dispatchEvent(new Event(type))}
    function ok(v,msg){if(!v)throw Error(msg)}
    let total=0
    for(const [id,n] of rows){
      set('site',id)
      ok(get('name').textContent.includes(id),'map')
      ok(get('target').textContent.includes(n),'value')
      get('zoom').click()
      ok(get('plan').viewBox.baseVal.width<400,'zoom')
      get('zoom').click()
      ok(get('plan').viewBox.baseVal.width===760,'reset')
      set('scrub',get('scrub').max,'input')
      ok(document.querySelectorAll('#plan polyline').length===2,'paths')
      ok(document.documentElement.scrollWidth<=innerWidth,'map width '+id)
    }
    for(const site of ['K601','K614'])for(const mode of ['gpt','hybrid']){
      set('ref',site);set('mode',mode)
      for(const [key,n] of Object.entries({ok:3,red:1,trip:2,absent:1,late:3,copy:2,stale:2,common:3})){
       document.querySelector('[data-event="'+key+'"]').click()
       ok(document.querySelectorAll('#log .observed').length===n,'observed '+key)
       ok(get('result').textContent.includes(key==='ok'?'通过':key==='common'?'误签':'复核'),'outcome '+key)
       if(key==='common')ok(get('result').textContent.includes('签收 3 / 3 站'),'false approval')
       ok(document.documentElement.scrollWidth<=innerWidth,'width '+key)
       total++
      }
    }
    return total
   },source.map(m=>[m.layout.id,m.stops[1].final_deg.toFixed(2)+'°']))
   assert.equal(count,32);assert.deepEqual(errors,[])
   console.log('MATCH',width,'32 maps / 32 cases')
   await page.close()
  }
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
