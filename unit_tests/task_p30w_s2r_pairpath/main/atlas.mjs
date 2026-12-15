import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { mkdirSync, existsSync, readFileSync } from 'node:fs'
import { resolve, dirname, join } from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
  paths:[new URL('../../../Tools/robodog_lab/web',import.meta.url).pathname,
         home+'/Workspace/RoboDog/Tools/robodog_lab/web',
         home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out]=process.argv.slice(2)
assert.ok(html && out,'node atlas.mjs /abs/巡检地图.html /abs/preview')
mkdirSync(out,{recursive:true})
const file=resolve(html), tests=[], href=pathToFileURL(file).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-background-networking','--disable-dev-shm-usage']
})
try{
 const page=await browser.newPage({offline:true,viewport:{width:1366,height:920}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('request',r=>{if(![href,'data:'].some(s=>r.url().startsWith(s)))errors.push(r.url())})
 await page.goto(href)
 const site=page.locator('#site')
 const tab=async key=>page.locator('[data-id="'+key+'"]').click()
 const snap=name=>page.screenshot({path:join(out,name+'.png'),fullPage:true})
 const rows=await page.evaluate(()=>{
   const data=JSON.parse(document.querySelector('#archive').textContent)
   return Object.entries(data.items).map(([s,item])=>[s,Object.fromEntries(Object.entries(item.runs).map(([tag,t])=>
      [tag,[Number(t.fields.complete),Number(t.fields.qualified),t.visits.length+Number(!!t.pending),t.fields.end_ms]]))])
 })
 assert.equal(rows.length,32)
 const inspect=async(s,pr,expect)=>{
   const v=await page.evaluate(async()=>{
     await Promise.all([...document.images].map(i=>i.decode()))
     const t=id=>document.getElementById(id)
     return {s:t('site').value,arm:document.querySelector('[data-id][aria-pressed=true]').dataset.id,
        status:t('status').textContent,n:document.images.length,w:document.documentElement.scrollWidth-innerWidth,
        p:t('line').getAttribute('points')?.split(' ').length??0,show:!t('timeline').hidden,
        jump:t('goto').children.length,end:t('position').textContent}
   })
   assert.equal(v.s,s);assert.equal(v.arm,pr);assert.equal(v.w,0)
   if(expect){
     assert.equal(v.n,expect[2]);assert.equal(v.show,true);assert.ok(v.p>2)
     assert.equal(v.status,expect[0]?expect[1]?'已返航 · 通过':'已返航 · 待复核':'超时锁止')
     assert.ok(v.end.includes((expect[3]/1000).toFixed(2)))
   }else{
     assert.equal(v.status,'未测试');assert.equal(v.p,0);assert.equal(v.n,0);assert.equal(v.show,false);assert.equal(v.jump,6)
   }
 }
 await snap('desktop')
 for(const pr of ['rx20','rx20p14','zeroDQ']){
   await tab(pr)
   for(const [s,arms] of rows){
     await site.selectOption(s)
     await inspect(s,pr,arms[pr])
     tests.push(!!arms[pr])
   }
 }
 assert.equal(tests.filter(Boolean).length,70);assert.equal(tests.filter(x=>!x).length,26)
 await page.locator('#goto button').first().click()
 assert.equal(await site.inputValue(),'V701')
 await page.locator('#mark').click()
 assert.equal(await page.locator('#clock').evaluate(e=>e.value===e.max),false)
 await snap('zeroDQ')
 await tab('rx20')
 await page.locator('#start').click()
 assert.equal(await page.locator('#clock').inputValue(),'0')
 await page.locator('#cross').click()
 const m=Number(await page.locator('#clock').inputValue())
 assert.ok(m>0)
 await page.locator('#stops button').first().click()
 assert.ok(Number(await page.locator('#clock').inputValue())>m)
 await page.locator('#finish').click()
 const result=async()=>page.locator('#counts').evaluate(e=>[Number(e.dataset.gaps),Number(e.dataset.first),Number(e.dataset.worst)])
 assert.deepEqual(await result(),[0,0,249224042])
 await page.locator('#phases button').nth(14).click()
 assert.deepEqual(await result(),[1,2776,255224042])
 await page.locator('#rx').focus()
 await page.keyboard.press('Home')
 assert.equal(await page.locator('#rx').inputValue(),'10')
 const budget=join(dirname(file),'分析','预算.csv')
 if(existsSync(budget)){
   const records=readFileSync(budget,'utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(','))
    .filter(r=>/^(recorded|zeroDQ|rx(10|12|14|15|20|25|30|35|40))$/.test(r[0]))
   assert.equal(records.length,220)
   const bad=await page.evaluate(records=>{
     const t=id=>document.getElementById(id)
     return records.filter(([label,offset,n,count,first,longest])=>{
       t('kind').value=label.startsWith('rx')?'fixed':label
       if(label.startsWith('rx'))t('rx').value=label.slice(2)
       t('phase').value=offset
       t('phase').dispatchEvent(new Event('input'))
       const d=t('counts').dataset
       return +n!==5293 || d.gaps!==count || d.first!==first || +d.worst!==Math.round(+longest*1e6)
     })
   },records)
   assert.deepEqual(bad,[])
   console.log('PASS budget 220 reference rows • 5293 transitions')
 }
 await page.locator('#pending').click()
 assert.equal(await site.inputValue(),'V706')
 assert.match(await page.locator('#position').innerText(),/277.60 s/)
 await tab('rx20p14')
 await site.selectOption('V706')
 assert.match(await page.locator('#stops').innerText(),/已拍未签/)
 assert.match(await page.locator('#scores').innerText(),/2 \/ 3/)
 await page.locator('#stops button').last().click()
 assert.match(await page.locator('#position').innerText(),/277.60 s/)
 await snap('pending')
 await page.locator('#restore').click()
 assert.deepEqual(await result(),[1,2776,255224042])
 for(const width of [390,320]){
   await page.setViewportSize({width,height:844})
   await site.selectOption('V712')
   await inspect('V712','rx20p14',rows[11][1].rx20p14)
   await snap('phone-'+width)
   await tab('zeroDQ')
   await inspect('V712','zeroDQ',null)
   await tab('rx20')
   await inspect('V712','rx20',rows[11][1].rx20)
   await tab('rx20p14')
 }
 assert.deepEqual(errors,[])
 console.log('PASS 32 maps • 70 simulated • 26 explicitly untested • V706 pending photo distinct from receipt • station clicks and timing inputs • 1366 / 390 / 320 • offline')
}finally{await browser.close()}
