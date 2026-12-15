const assert=require('node:assert/strict'),fs=require('node:fs'),{pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const dir=process.argv[2]||__dirname
 const path=dir+'/轮速保持.html'
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try{
  for(const width of [1440,390,820,320]){
   const page=await browser.newPage({viewport:{width,height:1050},offline:true})
   const errors=[]
   page.on('pageerror',err=>errors.push(err.message))
   page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,75))})
   await page.goto(pathToFileURL(path).href)
   if([1440,390].includes(width)&&!process.argv.includes('--verify'))
    await page.screenshot({path:dir+'/preview'+width+'.png',fullPage:true})
   let n=await page.evaluate(()=>{
    function test(q,label){if(!q)throw Error(label)}
    function change(id,value){$(id).value=value;$(id).dispatchEvent(new Event('change'))}
    let i=0,j=0
    test(d.arms.length===3&&d.clips.length===4,'inputs')
    for (let h=0;h<3;h++)for(let c=0;c<4;c++){
     $('models').children[h].click();$('clips').children[c].click()
     const row=d.rows[h][d.clips[c]]
     for(let k=0;k<=16;k++){
      if(!k)$('reset').click()
      else $('matrix').querySelectorAll('button')[k-1].click()
      const target=row.edges[k]
      test(arm===h&&axis===k&&clip===c,'axis')
      test($('axisHeading').textContent===label(k),'title')
      test($('detail').querySelector('.chosen').children[1].textContent===signed(target.delta),'error')
      test($('detail').querySelector('.chosen .tag').classList.contains(target.status),'screen')
      if(target.real!==null)test($('bars').querySelector('b').textContent===f(target.real),'real')
      test(document.documentElement.scrollWidth<=innerWidth,'wide '+innerWidth+' '+h+' '+k)
      i++
     }
     for(const key in row.values){
      change('window',key)
      test($('trends').querySelectorAll('tr')[2].children[h+1].textContent.startsWith(f(row.values[key][1],3)),'rmse')
     }
     $('pre').open=true
     for(const key in row.before){
      change('threshold',key)
      test($('prior').querySelectorAll('tr').length===5,'strict table')
      test(document.documentElement.scrollWidth<=innerWidth,'strict width')
      j++
     }
    }
    test(!/undefined|NaN|Infinity/.test(document.body.innerText),'values')
    return [i,j]
   })
   assert.deepEqual(n,[204,36]);assert.deepEqual(errors,[])
   console.log('MATCH',width,...n)
   await page.close()
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
