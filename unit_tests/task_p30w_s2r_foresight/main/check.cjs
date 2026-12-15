const assert=require('node:assert/strict'),fs=require('node:fs'),{pathToFileURL}=require('node:url')
const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
;(async()=>{
 const b=await chromium.launch({headless:true,args:['--disable-background-networking']})
 const root=process.argv[2],obj=JSON.parse(fs.readFileSync(root+'/判读/轨迹.json','utf8'))
 try{
  for(const width of [1440,390,1024,768,320]){
   const errors=[]
   const page=await b.newPage({viewport:{width,height:930},offline:true})
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',r=>{if(!r.url().startsWith('file:')&&!r.url().startsWith('data:'))errors.push(r.url().slice(0,70))})
   await page.goto(pathToFileURL(root+'/巡检预判.html').href)
   if([1440,390].includes(width))await page.screenshot({path:root+'/preview'+width+'.png',fullPage:true})
   const result=await page.evaluate(async obj=>{
     let n=0,k=0,h=0,ok=0
     const v=id=>document.getElementById(id)
     const check=(p,s)=>{if(!p)throw Error(s)}
     for(const item of obj.maps)for(const [g,r] of Object.entries(item.events)){
       v('choice').value=item.id;v('choice').dispatchEvent(new Event('change'))
       document.querySelector('[data-key="'+g+'"]').click()
       check(v('title').textContent.includes(item.id),'selection')
       check(document.documentElement.scrollWidth<=innerWidth,'scroll '+innerWidth+' '+item.id)
       check(v('result').textContent.endsWith('· 通过')===!!r.screen,'screen')
       check(!!v('dot1')===!!r.alternate,'paired')
       check(v('shot').hidden===!r.base.image,'image')
       if(r.base.image){await v('shot').decode();check(v('shot').naturalWidth>0,'image bytes')}
       v('slider').value=v('slider').max;v('slider').dispatchEvent(new Event('input'))
       ;[r.base,r.alternate].forEach((q,i)=>{
          if(!q)return
          const [,x,y]=q.path.at(-1),dot=v('dot'+i)
          check(Math.abs(dot.cx.baseVal.value-50*x)<.001&&Math.abs(dot.cy.baseVal.value-560+50*y)<.001,'end')
       })
       n++;k+=!!r.alternate;h+=(item.decision==='REVIEW');ok+=r.screen
     }
     v('grid').firstElementChild.click()
     check(v('choice').value==='J501','grid')
     v('play').click();await new Promise(r=>setTimeout(r,148));v('play').click()
     check(+v('slider').value>0,'playback')
     return [n,k,h,ok]
   },obj)
   assert.deepEqual(errors,[])
   assert.deepEqual(result,[120,18,6,obj.selected])
   console.log(width,'MATCH',...result)
   await page.close()
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
