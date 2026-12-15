/** Verify local interaction and every geometric case without network or GPU. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {mkdirSync} from 'node:fs'
import {resolve,join} from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
 paths:[fileURLToPath(new URL('../../../Tools/robodog_lab/web',import.meta.url)),
        home+'/Workspace/RoboDog/Tools/robodog_lab/web',
        home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out]=process.argv.slice(2)
assert.ok(html&&out,'node gallery.mjs /abs/环境地图册.html /abs/screens')
mkdirSync(out,{recursive:true})
const href=pathToFileURL(resolve(html)).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage','--disable-extensions']
})
try{
 for(const [width,height] of [[1280,990],[390,844]]){
  const page=await browser.newPage({offline:true,viewport:{width,height},reducedMotion:'reduce'})
  const errors=[]
  page.setDefaultTimeout(6000)
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(r.url()!==href&&!r.url().startsWith('data:'))errors.push(r.url())})
  await page.goto(href)
  assert.deepEqual(errors,[])
  assert.equal(await page.locator('#family option').count(),124)
  assert.equal(await page.locator('#site option').count(),532)
  assert.equal(await page.locator('#modes button').count(),5)
  assert.equal(await page.inputValue('#site'),'V708')
  const shot=tag=>page.screenshot({path:join(out,'地图册'+width+tag+'.png'),fullPage:true})
  await shot('')
  const setMode=m=>page.locator('#modes button[data-mode="'+m+'"]').click()
  await page.check('#overlay')
  assert.equal(await page.locator('#map .reference').count(),4)
  await page.locator('#steps button[data-leg="1"]').click()
  assert.match(await page.innerText('#legInfo'),/重派工单/)
  await setMode('isolated')
  assert.equal(await page.locator('#map .extra').count(),2)
  assert.equal(await page.innerText('#outcome'),'原地停止')
  await shot('隔断')
  await setMode('reject')
  assert.equal(await page.locator('#map .segment').count(),0)
  assert.equal(await page.locator('#steps button').count(),0)
  await page.click('#reset')
  await page.selectOption('#family','纸品生产')
  assert.ok(await page.locator('#site option').count()>=4)
  await page.selectOption('#site','F02')
  await page.click('#prev')
  assert.equal(await page.inputValue('#site'),'F01')
  await page.click('#next')
  assert.equal(await page.inputValue('#site'),'F02')
  await page.locator('#thumbs [data-site="F03"]').click()
  assert.equal(await page.inputValue('#site'),'F03')
  await page.fill('#search','__EMPTY__')
  assert.ok(await page.isVisible('#empty'))
  assert.ok(await page.isDisabled('#site'))
  await page.click('#reset')
  await page.fill('#search','v708')
  assert.equal(await page.locator('#site option').count(),1)
  await page.click('#reset')
  await page.locator('#choices [data-outcome="returned"]').click()
  assert.equal(await page.locator('#site option').count(),25)
  assert.equal(await page.innerText('#outcome'),'未完成，已返航')
  await page.click('#reset')
  const output=await page.evaluate(full=>{
   const read=id=>document.getElementById(id)
   const data=JSON.parse(read('payload').textContent)
   const counts={complete:0,returned:0,stopped:0,refused:0}
   const tests=data
   if(full){
    for(const opt of [...read('family').options].slice(1)){
     read('family').value=opt.value;read('family').dispatchEvent(new Event('change'))
     const found=Array.from(read('site').options,o=>o.value)
     const expected=data.filter(x=>x.family===opt.value).map(x=>x.site)
     if(!found.length||found.join('|')!==expected.join('|'))throw Error('family mismatch '+opt.value)
    }
    read('reset').click()
   }
   let visited=0
   for(const b of read('modes').children){
    b.click()
    const k=b.dataset.mode
    for(const s of tests){
     read('site').value=s.site; read('site').dispatchEvent(new Event('change'))
     const t=s.runs[k], svg=read('map')
     if(read('code').textContent!==s.site||read('outcome').dataset.key!==t.outcome||
      read('title').textContent!==s.label||svg.querySelectorAll('.node').length!==4||
      svg.querySelectorAll('.segment').length!==t.legs.length||svg.querySelectorAll('.extra').length!==t.extra.length||
      svg.querySelectorAll('.fixed').length!==s.boxes.length||!read('metrics').textContent.includes(t.distance.toFixed(2))||
      !svg.getAttribute('aria-label').includes(s.site))throw Error('map mismatch '+s.site+' '+k)
     if(!full&&visited%25===0&&document.documentElement.scrollWidth>innerWidth)throw Error('overflow '+s.site+' '+k)
     counts[t.outcome]++
     visited++
    }
   }
   return {visited,counts,width:document.documentElement.scrollWidth}
  },width>600)
  assert.equal(output.visited,2660)
  assert.deepEqual(output.counts,{complete:1009,returned:534,stopped:585,refused:532})
  assert.ok(output.width<=width)
  assert.deepEqual(errors,[])
  console.log(JSON.stringify({width,...output,errors}))
  await page.close()
 }
}finally{await browser.close()}
