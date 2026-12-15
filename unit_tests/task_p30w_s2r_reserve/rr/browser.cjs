const {chromium}=require(process.env.HOME+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core')
const assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.HOME+'/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell',args:['--disable-gpu']})
 try{
 const p=await b.newPage({offline:true,viewport:{width:1260,height:830}})
 const errs=[];p.on('pageerror',e=>errs.push(e.message))
 await p.goto(require('url').pathToFileURL(__dirname+'/轮地对照.html').href)
 console.log(await p.locator('#read').textContent())
 assert.equal(await p.locator('#matrix tr').count(),19)
 for(let i=0;i<4;i++){
 await p.locator('nav button').nth(i).click()
 await p.locator('#left').click()
 await p.locator('#right').click()
 await p.locator('#matrix button').last().click()
 assert.equal(await p.locator('#slider').getAttribute('max'),'39')
 await p.locator('#slider').fill('25')
 console.log(await p.locator('#name').textContent(),await p.locator('#time').textContent())
 await p.locator('#matrix button').first().click()
 assert.equal(await p.locator('svg').count(),3)
 }
 for(let width of [390,950,1300]){
  await p.setViewportSize({width,height:770})
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
 }
 assert.deepEqual(errs,[]);console.log('OK')
 }finally{await b.close()}
})()
