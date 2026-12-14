const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const http = require('node:http');
const path = require('node:path');
const playwright = require('playwright');
const engine = process.env.GENESIS_BROWSER || 'chromium';
assert(['chromium','webkit'].includes(engine));
const root = path.join(__dirname, '../versions/genesis-adaptive-20261214');
const prefix = 'genesis.preview.20261214.';
const queueKey = prefix + 'genesis-adaptive-v1';
const weightsKey = prefix + 'genesis.orbe.local-links.v1';
const allowed = new Set(['index.html','adaptive-runtime.js','adaptive-ui-faces.js','llm-worker.js']);
const server = http.createServer(async(req,res)=>{
  const name = new URL(req.url,'http://localhost').pathname.slice(1) || 'index.html';
  if(!allowed.has(name)){res.writeHead(404);res.end();return;}
  try{const data=await fs.readFile(path.join(root,name));res.writeHead(200,{'Content-Type':name.endsWith('.html')?'text/html; charset=utf-8':'text/javascript; charset=utf-8'});res.end(data);}
  catch(e){res.writeHead(500);res.end(String(e));}
});
(async()=>{
  let browser;
  try{
    await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
    const base='http://127.0.0.1:'+server.address().port;
    browser=await playwright[engine].launch({headless:true});
    await fs.mkdir('test-results/genesis',{recursive:true});
    for(const expectAccepted of [false,true]){
      const context=await browser.newContext({viewport:{width:393,height:852},deviceScaleFactor:3,isMobile:true,hasTouch:true});
      const errors=[],external=[];
      await context.route('**/*',route=>{
        if(new URL(route.request().url()).origin===base)return route.continue();
        external.push(route.request().url());return route.abort();
      });
      // Exercise deterministic CPU reference and explicit missing-WebGPU fallback.
      await context.addInitScript(()=>Object.defineProperty(navigator,'gpu',{value:undefined,configurable:true}));
      const page=await context.newPage();page.on('pageerror',err=>errors.push(String(err)));
      const by=id=>page.locator('#'+id);
      await page.goto(base);
      await page.waitForFunction(()=>window.GenesisPilot&&window.GenesisInspect);
      const canvas=await by('cv').boundingBox();
      assert(canvas&&canvas.width>=365&&canvas.height>=500,'large mobile canvas');
      assert.equal(await by('orbe-drawer').isVisible(),false,'drawer closed on arrival');
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'no horizontal overflow');
      await page.waitForFunction(()=>Number(document.getElementById('stat-fired').textContent)>0);
      assert.equal(await by('cycle-badge').textContent(),'Cycle inactif');
      assert.equal(await page.evaluate(()=>readOrbeVisualShell().view),'deform');
      await page.screenshot({path:'test-results/genesis/dynamic-orbe-'+expectAccepted+'.png',fullPage:true});
      await by('orbe-functions').click();
      await by('shell-view').selectOption('equal');
      await by('drawer-close').click();
      const shell=await page.evaluate(()=>readOrbeVisualShell());
      assert.equal(shell.view,'equal');assert.equal(shell.audit.F,11);assert(shell.audit.relativeSpread<1e-12);
      await page.waitForFunction(()=>readOrbeInternalSnapshot().nodes?.length===20);
      assert.equal(await page.evaluate(()=>readOrbeInternalSnapshot().graph.synapses),49);
      await page.screenshot({path:'test-results/genesis/equal-shell-'+expectAccepted+'.png',fullPage:true});
      await by('orbe-functions').click();
      await by('shell-view').selectOption('deform');assert.equal(await page.evaluate(()=>readOrbeVisualShell().view),'deform');
      await by('shell-view').selectOption('equal');assert.deepEqual(await page.evaluate(()=>readOrbeVisualShell().vertices),shell.vertices);
      await by('shell-opacity').evaluate(e=>{e.value='0';e.dispatchEvent(new Event('input',{bubbles:true}));});
      await by('shell-opacity').evaluate(e=>{e.value='10';e.dispatchEvent(new Event('input',{bubbles:true}));});
      await by('drawer-close').click();
      await by('orbe-functions').click();
      await by('zoom-in').click();assert.equal(await by('zoom-value').textContent(),'125 %');
      await by('zoom-reset').click();assert.equal(await by('zoom-value').textContent(),'100 %');
      await by('drawer-close').click();
      assert.equal(await by('orbe-drawer').isVisible(),false);
      await by('cv').tap({position:{x:canvas.width/2,y:canvas.height/2}});
      assert.equal(await by('edu-inspector').evaluate(e=>e.open),true,'tap opens face inspector');
      assert.equal(await page.evaluate(()=>readOrbeGeometrySnapshot().faces.length),11);
      await by('edu-face-picker').locator('button').nth(10).click();
      assert(await by('face-card').isVisible());
      assert.equal(await by('face-index').textContent(),'F10');
      assert.match(await by('face-meaning').textContent(),/C20/);
      assert.match(await by('edu-data').textContent(),/Face sélectionnée F10/);
      await by('drawer-close').click();await by('orbe-full').click();
      await by('cv').tap();assert.equal(await by('orbe-drawer').isVisible(),true);
      assert.equal(await page.evaluate(()=>document.body.classList.contains('clean')),true);
      await by('drawer-close').click();await by('leave-clean').click();await by('orbe-activity').click();
      assert.equal(await by('orbe-drawer').isVisible(),true);
      await by('orbe-menu-6').click();
      const archive=await page.evaluate(()=>GenesisSnapshotIO.encode(readOrbeFaceSnapshot()));
      const storedBefore=await page.evaluate(()=>JSON.stringify(localStorage));
      await by('snapshot-import').setInputFiles({name:'observation.json',mimeType:'application/json',buffer:Buffer.from(archive)});
      await page.waitForFunction(()=>document.getElementById('snapshot-status').textContent.includes('lecture seule'));
      assert.equal(await page.evaluate(()=>JSON.stringify(localStorage)),storedBefore);
      await by('snapshot-import').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{}')});
      await page.waitForFunction(()=>document.getElementById('snapshot-status').textContent.includes('Import refusé'));
      await by('orbe-menu-2').click();
      await by('world-contract').selectOption('v1');assert(await by('world-predict').isDisabled());
      await by('world-contract').selectOption('v2');assert(await by('world-predict').isDisabled());
      await by('drawer-close').click();
      await by('cv').focus();await page.keyboard.press('ArrowRight');
      assert(await by('orbe-drawer').isVisible());assert.match(await by('edu-data').textContent(),/Face sélectionnée F/);
      await by('orbe-menu-5').click();await by('llm-load').click();
      assert.match(await by('llm-status').textContent(),/WebGPU\/Worker absent/);
      await by('orbe-menu-4').click();await by('cycle-mode').selectOption('wake');await by('cycle-enable').check();
      await by('drawer-close').click();
      const question=expectAccepted?"Comment une batterie stocke-t-elle l'énergie ?":"Pourquoi une étoile brille ?";
      await by('question').fill(question);await by('question-form').locator('button').click();
      assert.match(await by('question-result').textContent(),/Zones les plus actives/);
      await by('orbe-functions').click();await by('orbe-menu-3').click();await by('learn-local').check();await by('remember-good').click();await by('remember-good').click();
      const queued=await page.evaluate(key=>JSON.parse(localStorage.getItem(key)),queueKey);
      assert.equal(queued.queue.length,1);assert.equal(queued.queue[0].status,'pending');
      await by('drawer-close').click();await by('back-live').click();await by('orbe-functions').click();await by('orbe-menu-4').click();await by('cycle-mode').selectOption('nrem');
      const status=expectAccepted?'accepted':'rejected';
      await page.waitForFunction(({key,status})=>JSON.parse(localStorage.getItem(key)||'{}').queue?.[0]?.status===status,{key:queueKey,status},{timeout:20000});
      const revision=await page.evaluate(key=>JSON.parse(localStorage.getItem(key)||'{}').revision??0,weightsKey);
      assert.equal(revision,expectAccepted?1:0);
      assert.equal(await page.evaluate(()=>localStorage.getItem('genesis.orbe.local-links.v1')),null,'stable memory untouched');
      assert.deepEqual(errors,[],'no uncaught page error');assert.deepEqual(external,[],'no external requests before LLM opt-in');
      await page.screenshot({path:'test-results/genesis/'+status+'.png',fullPage:true});
      console.log(JSON.stringify({scenario:status,revision,canvas:{width:canvas.width,height:canvas.height},pageErrors:errors,externalRequests:external}));
      await context.close();
    }
  }finally{if(browser)await browser.close();await new Promise(resolve=>server.close(resolve));}
})().catch(err=>{console.error(err);process.exitCode=1;});
