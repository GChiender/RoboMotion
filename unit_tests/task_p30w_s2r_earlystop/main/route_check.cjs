const {chromium}=require('~/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
const assert=require('node:assert/strict'), {pathToFileURL}=require('node:url')
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-background-networking']})
 try {
 for (const width of [1366,390,320]) {
    const page=await browser.newPage({viewport:{width,height:1000},offline:true})
    const errors=[]
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
    page.on('pageerror',e=>errors.push(e.message))
    await page.goto(pathToFileURL(process.argv[2]).href)
    let n=0
    for(const id of ['V909','V910','V911','V912']){
     await page.getByRole('button',{name:id}).click()
     for(const name of ['once_early','return_early','once_late','return_late']){
       await page.selectOption('#choice',name)
       const expected=name.startsWith('return')?'8 秒转复核':name.endsWith('late')&&['V909','V911'].includes(id)?'到位复核失败':'通过'
       assert.equal(await page.locator('strong').nth(1).innerText(),expected)
       for(const k of ['base','more']){
        await page.selectOption('#policy',k)
        assert.ok((await page.locator('#name').innerText()).includes(id))
        assert.ok((await page.locator('polyline').last().getAttribute('points')).length>100)
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
        if(process.env.PAGE_CAPTURE && n===1)await page.screenshot({path:process.env.PAGE_CAPTURE+'/'+width+'.png',fullPage:true})
        n++
       }
     }
    }
    assert.deepEqual(errors,[])
    console.log('MATCH',width,n)
    await page.close()
 }
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
