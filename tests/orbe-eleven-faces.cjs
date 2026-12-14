const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),pre='versions/genesis-adaptive-20261214/';
const read=p=>fs.readFileSync(path.join(root,p),'utf8');
function boot(html,extra){
 const ids=new Map(),storageMap=new Map(),timers=[],intervals=[],listeners={};let next,document;
 const paint={arcs:0,faceFills:[]};
 class E{
 constructor(){this.children=[];this.dataset={};this.style={};this.value='';this.disabled=false;this.checked=false;this.clientWidth=377;this.clientHeight=605;this.hidden=false;this.open=false;this.listeners={};this.textContent='';this.scrollTop=0;const set=new Set();this.classList={add:x=>set.add(x),remove:x=>set.delete(x),contains:x=>set.has(x),toggle:x=>set.has(x)?(set.delete(x),false):(set.add(x),true)};}
 append(...a){this.children.push(...a)}replaceChildren(...a){this.children=a}contains(a){return this.children.includes(a)}setAttribute(k,v){this[k]=v}addEventListener(k,f){(this.listeners[k]??=[]).push(f)}focus(){document.activeElement=this}blur(){document.activeElement=null}querySelector(){return new E()}scrollIntoView(){}setPointerCapture(){}getBoundingClientRect(){return{left:0,top:0}}click(){this.focus();this.onclick?.();for(const f of this.listeners.click||[])f()}getContext(){let closed=false;return new Proxy({},{get:(o,k)=>k==='createRadialGradient'?()=>({addColorStop(){}}):k==='beginPath'?()=>{closed=false;}:k==='closePath'?()=>{closed=true;}:k==='arc'?()=>{paint.arcs++;}:k==='fill'?()=>{if(closed)paint.faceFills.push(o.globalAlpha);}:()=>{},set:(o,k,v)=>{o[k]=v;return true;}});}
 }
 for(const match of html.matchAll(/<([a-z][\w-]*)\b[^>]*\bid="([^"]+)"[^>]*>/gi)){let e=new E();e.hidden=/\shidden\b/.test(match[0]);e.open=/\sopen\b/.test(match[0]);e.tagName=match[1].toUpperCase();ids.set(match[2],e)}
 document={getElementById:id=>{if(!ids.has(id))throw Error('missing '+id);return ids.get(id)},querySelectorAll:()=>[],createElement:()=>new E(),body:new E(),activeElement:null};
 const e=id=>document.getElementById(id);
 const storage={getItem:k=>storageMap.get(k)??null,setItem:(k,v)=>storageMap.set(k,v),removeItem:k=>storageMap.delete(k)};
 const ctx={document,confirm:()=>true,navigator:{},devicePixelRatio:1,requestAnimationFrame:f=>{next=f},performance:{now:()=>Date.now()},setTimeout:f=>{timers.push(f);return timers.length},clearTimeout(){},setInterval:f=>{intervals.push(f);return intervals.length},console:{log(){},warn(){},error(){}},localStorage:storage,addEventListener(k,f){(listeners[k]??=[]).push(f)},isSecureContext:true};
 const args={window:ctx,globalThis:ctx,document,navigator:ctx.navigator,devicePixelRatio:1,requestAnimationFrame:ctx.requestAnimationFrame,performance:ctx.performance,setTimeout:ctx.setTimeout,clearTimeout:ctx.clearTimeout,setInterval:ctx.setInterval,confirm:()=>true,console:ctx.console};
 const inline=[...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(x=>x[1]).filter(x=>x.trim()).join('\n');
 // Function scope stands in for browser global lexical environment.
 const body=inline.replace('const SNN=globalThis.GenesisSNN;','const GenesisFaceReadout=globalThis.GenesisFaceReadout,GenesisHendecahedron=globalThis.GenesisHendecahedron;\nconst SNN=globalThis.GenesisSNN;')+extra;
 const x=new Function(...Object.keys(args),body+'\nreturn {read:()=>({n,shape:!!shape,rev:model.revision,ticks:activeSnn.ticks,openMenu,inspectedFace}),draw,hit:()=>hitFaces,record:recordSpike,reset:resetVoiceWindow,configure,geometryFor,shape:()=>shape,weights:()=>W};')(...Object.values(args));
 let f=0;const advance=(count=1)=>{for(let i=0;i<count;i++){paint.arcs=0;paint.faceFills.length=0;next(++f*17);while(timers.length)timers.shift()();}};
 return {ctx,x,e,document,storageMap,advance,intervals,paint};
}
function tests(preview,expected){
 const html=read(preview?pre+'index.html':'index.html');
 const extra=preview?'\n'+read(pre+'adaptive-runtime.js')+'\nconst GenesisAdaptive=globalThis.GenesisAdaptive;\n'+read(pre+'adaptive-ui-faces.js'):'';
 const {ctx,x,e,document,storageMap,advance,intervals,paint}=boot(html,extra),results=[];
 const test=(label,fn)=>{fn();results.push(label);};
 const eq=(a,b)=>assert.equal(a,b);
 const H=ctx.GenesisHendecahedron,F=ctx.GenesisFaceReadout;
 const ref=()=>ctx.readOrbeGeometrySnapshot(),snap=()=>ctx.readOrbeFaceSnapshot();
 const tap=i=>{const face=x.hit().find(f=>i===undefined||f.i===i);assert(face,'face visible');const event={clientX:face.points.reduce((a,p)=>a+p[0],0)/face.points.length,clientY:face.points.reduce((a,p)=>a+p[1],0)/face.points.length,pointerId:1};e('cv').onpointerdown(event);e('cv').onpointerup(event);return face.i;};
 test('reference not measured',()=>{eq(ref().status,'référence');eq(ref().rates,null);eq(ref().faces.length,11);eq(snap(),null);assert(e('orbe-drawer').hidden);});
 test('default dynamic render keeps particles and translucent core',()=>{
  eq(ctx.readOrbeVisualShell().view,'deform');eq(e('shell-view').value,'deform');
  advance(2);assert(paint.arcs>20,'the historical particle halo is drawn');
  assert(paint.faceFills.length>=1&&paint.faceFills.some(a=>a>0));
  assert(paint.faceFills.every(a=>a>=0&&a<=.1+1e-12),'no opaque polygon at default opacity');
  const storage=JSON.stringify([...storageMap]);
  e('shell-opacity').value='0';advance(1);assert(paint.faceFills.length>=1&&paint.faceFills.every(a=>a===0));
  e('shell-opacity').value='10';advance(1);assert(paint.arcs>20);
  eq(JSON.stringify([...storageMap]),storage);x.reset();
 });
 test('disjoint complete group assignment',()=>{assert.deepEqual(F.groups.flat().slice().sort((a,b)=>a-b),Array.from({length:20},(_,i)=>i));assert.deepEqual(F.groups[10],[19]);});
 test('C20 alone lights F10 with no hub coactivity',()=>{x.reset();const initial=ctx.readOrbeVisualShell().vertices;for(let i=0;i<12;i++){const f=new Uint32Array(80);f[19*4+2]=1;x.record(f);}const s=snap();eq(s.rates[10],1);eq(s.coactivity,0);eq(s.active,1);eq(ctx.readOrbeWidgetSnapshot().levels[10],0);eq(ctx.readOrbeWidgetSnapshot(2).rates[10],1);eq(ref().faces.length,11);eq(ref().audit.euler,2);assert.notDeepEqual(ctx.readOrbeVisualShell().vertices,initial,'measured C20 changes the dynamic core');});
 test('coactivity alone is not F10',()=>{x.reset();for(let i=0;i<12;i++){const f=new Uint32Array(80);if(i===0)f[2*4+2]=1;if(i===2)f[5*4+2]=1;x.record(f);}eq(snap().rates[10],0);assert(snap().coactivity>0);});
 test('silence remains a measured solid',()=>{x.reset();for(let i=0;i<12;i++)x.record(new Uint32Array(80));eq(ref().status,'mesuré');assert(ref().rates.every(v=>v===0));eq(ref().faces.length,11);eq(e('stat-fired').textContent,'0');});
 test('raw and projected replicas agree',()=>{for(const copies of [1,4,16,256]){const raw=new Uint32Array(80*copies);for(let i=0;i<20;i++)for(let j=0;j<copies;j++)raw[4*(i*copies+j)+2]=+(j%3===0);const projected=ctx.GenesisDiagnostics.projectState(raw,copies);assert.deepEqual(F.measure([raw],copies),F.measure([projected],copies));}});
 test('F10 denominator and 100-window empirical variance',()=>{x.reset();for(let w=0;w<100;w++)for(let i=0;i<12;i++){const f=new Uint32Array(80);f[19*4+2]=w%2;x.record(f);}const q=ctx.readOrbeFaceStatistics();eq(q.windows,100);eq(q.spikes[10],12);eq(q.opportunities[10],12);eq(q.rates[10],1);assert(Math.abs(q.variance[10]-25/99)<1e-12);eq(q.coact_hubs,0);eq(ctx.readOrbeReadoutContract(1).slots[10],'coact_hubs');eq(ctx.readOrbeReadoutContract(2).slots[10],'F10');x.reset();eq(ctx.readOrbeFaceStatistics(),null);});
 test('live forecast evaluated only on next window',()=>{
  x.reset();
  for(let i=0;i<12;i++)x.record(new Uint32Array(80));
  const first=ctx.readOrbeLiveWorld();
  eq(first.last,null);eq(first.next.length,11);
  for(let i=0;i<12;i++)x.record(new Uint32Array(80));
  assert.deepEqual(ctx.readOrbeLiveWorld().last.prediction,first.next);
  x.reset();
 });
 test('geometry cached across animation frames',()=>{const before=x.geometryFor();advance(2);eq(x.geometryFor(),before);});
 test('equal shell fixed, graph measured, no invented internal activity',()=>{
  e('shell-view').value='equal';e('shell-view').onchange();
  const E=ctx.GenesisEqualShell,base=ctx.readOrbeVisualShell(),stats=base.audit;
  eq(base.view,'equal');eq(stats.F,11);eq(stats.euler,2);eq(stats.V,18);eq(stats.E,27);assert(stats.relativeSpread<1e-12);assert(E.positions.every(p=>E.inside(p)));
  x.reset();eq(ctx.readOrbeInternalSnapshot().position,null);
  for(let i=0;i<12;i++)x.record(new Uint32Array(80));
  const quiet=ctx.readOrbeInternalSnapshot();eq(quiet.position,null);eq(quiet.spiking,0);eq(quiet.graph.n,20);eq(quiet.graph.synapses,49);
  const a=new Uint32Array(80);a[19*4+2]=1;a[19*4+3]=1024;x.record(a);
  const q=ctx.readOrbeInternalSnapshot();eq(q.nodes[19].spike,1);eq(q.nodes[19].trace,1);assert.deepEqual(q.position,E.positions[19]);assert(E.inside(q.position));
  assert.deepEqual(ctx.readOrbeVisualShell().vertices,base.vertices);
  q.nodes[19].trace=0;eq(ctx.readOrbeInternalSnapshot().nodes[19].trace,1);
  const w=x.weights(),G=ctx.GenesisDiagnostics;
  for(const copies of [1,4,16,256]){const ww=copies===1?w:G.expand(w,copies),vals=G.values(ww),g=E.graph(ww,vals);eq(g.synapses,Array.from(vals).filter(Boolean).length);eq(g.n,copies*20);}
  e('shell-view').value='deform';e('shell-view').onchange();eq(ctx.readOrbeVisualShell().view,'deform');eq(ctx.readOrbeVisualShell().faces.length,11);
  e('shell-view').value='equal';e('shell-view').onchange();assert.deepEqual(ctx.readOrbeVisualShell().vertices,base.vertices);x.reset();
 });
 test('eleven distinct planes selectable',()=>{e('shell-view').value='deform';e('shell-view').onchange();eq(new Set(ctx.readOrbeVisualShell().faces.map(f=>f.normal.join(','))).size,11);e('orbe-activity').click();for(let i=0;i<11;i++){e('edu-face-picker').children[i].click();advance(1);eq(tap(i),i);}e('drawer-close').click();e('shell-view').value='equal';e('shell-view').onchange();});
 test('all eleven faces selectable with matching live measurements',()=>{
  x.reset();for(let i=0;i<12;i++){const f=new Uint32Array(80);f[4*i+2]=1;x.record(f);}
  e('orbe-activity').click();eq(e('edu-face-picker').children.length,11);
  for(let i=0;i<11;i++){
   e('edu-face-picker').children[i].click();advance(1);eq(tap(i),i);
   eq(x.read().inspectedFace,i);assert(!e('edu-inspector').hidden);
   eq(e('face-card').hidden,false);eq(e('face-index').textContent,'F'+i);
   assert(e('face-name').textContent.length>0);
   const stats=ctx.readOrbeFaceStatistics();
   eq(e('face-count').textContent,String(stats.opportunities[i]/stats.steps));
   eq(e('face-spikes').textContent,String(stats.spikes[i]));
   eq(e('face-rate').textContent,(stats.rates[i]*100).toFixed(2).replace('.',',')+' %');
  }
  e('drawer-close').click();eq(e('face-card').hidden,true);
 });
 test('a tap near an outer tip selects one of its visible faces',()=>{
  for(const [pointerType,offset] of [['mouse',4],['touch',10]]){
   advance(1);
   const faces=x.hit(),tip=faces.flatMap(f=>f.points).sort((a,b)=>a[0]-b[0])[0];
   const event={clientX:tip[0]-offset,clientY:tip[1],pointerId:1,pointerType};
   e('cv').onpointerdown(event);e('cv').onpointerup(event);
   assert(!e('face-card').hidden);
   assert(faces.some(f=>f.i===x.read().inspectedFace&&f.points.includes(tip)));
   e('drawer-close').click();
  }
 });
 test('normal and clean-mode touch',()=>{advance(1);const i=tap();eq(x.read().inspectedFace,i);e('drawer-close').click();e('orbe-full').click();assert(document.body.classList.contains('clean'));advance(1);const j=tap();eq(x.read().inspectedFace,j);assert(!e('orbe-drawer').hidden);assert(document.body.classList.contains('clean'));e('drawer-close').click();assert(e('orbe-drawer').hidden);e('leave-clean').click();assert(!document.body.classList.contains('clean'));});
 test('rotation gesture not a selection',()=>{advance(1);const ev={clientX:180,clientY:280,pointerId:1};e('cv').onpointerdown(ev);e('cv').onpointermove({...ev,clientX:220});e('cv').onpointerup({...ev,clientX:220});assert(e('orbe-drawer').hidden);});
 test('menus and zoom preserved',()=>{e('orbe-functions').click();e('zoom-in').click();eq(e('zoom-value').textContent,'125 %');for(let i=0;i<(preview?6:4);i++){e('orbe-menu-'+i).click();assert(!e('orbe-panel-'+i).hidden);assert(e('edu-inspector').hidden);}e('drawer-close').click();});
 test('question replay matches old measured trace and v2 group counts',()=>{e('question').value=expected===1?"Comment une batterie stocke-t-elle l'énergie ?":"Pourquoi une étoile brille ?";e('question-form').onsubmit({preventDefault(){}});assert(x.read().shape);const shape=x.shape(),s=snap();eq(s.source,'replay');assert.deepEqual(s.rates,F.measure(shape.frames,x.read().n/20));assert.deepEqual(ctx.readOrbeWidgetSnapshot().levels,shape.levels);eq(s.coactivity,shape.rates[10]);assert(ref().faces.length===11);const copy=ctx.readOrbeFaceSnapshot();copy.rates[10]=123;assert(snap().rates[10]<=1);});
 test('memory halo is not a spike or geometry input',()=>{e('learn-local').checked=false;const before=JSON.stringify(x.shape().frames),rates=JSON.stringify(snap().rates),mesh=JSON.stringify(ref().vertices);e('remember-good').click();advance(2);eq(JSON.stringify(x.shape().frames),before);eq(JSON.stringify(snap().rates),rates);eq(JSON.stringify(ref().vertices),mesh);e('forget-memory').click();eq(JSON.stringify(x.shape().frames),before);eq(JSON.stringify(ref().vertices),mesh);});
 test('zoom and repeated question preserve replay bytes',()=>{const before=JSON.stringify(x.shape().frames),rates=JSON.stringify(snap().rates),mesh=JSON.stringify(ref().vertices);e('orbe-functions').click();for(let i=0;i<20;i++)e('zoom-in').click();e('zoom-reset').click();e('drawer-close').click();advance(2);eq(JSON.stringify(x.shape().frames),before);eq(JSON.stringify(snap().rates),rates);eq(JSON.stringify(ref().vertices),mesh);for(let i=0;i<2;i++){e('question-form').onsubmit({preventDefault(){}});eq(JSON.stringify(x.shape().frames),before);eq(JSON.stringify(ref().vertices),mesh);}});
 test('opacity and shell selection do not alter measured replay',()=>{
  const before=JSON.stringify(x.shape().frames),rates=JSON.stringify(snap().rates),w=JSON.stringify(x.weights()),shell=JSON.stringify(ctx.readOrbeVisualShell().vertices);
  for(const v of ['0','30','10']){e('shell-opacity').value=v;advance(2);eq(JSON.stringify(x.shape().frames),before);eq(JSON.stringify(snap().rates),rates);eq(JSON.stringify(ctx.readOrbeVisualShell().vertices),shell);}
  e('shell-view').value='deform';e('shell-view').onchange();advance(1);eq(JSON.stringify(snap().rates),rates);
  e('shell-view').value='equal';e('shell-view').onchange();advance(1);eq(JSON.stringify(x.weights()),w);eq(JSON.stringify(ctx.readOrbeVisualShell().vertices),shell);
 });
 if(preview){
 test('adaptive sleep pauses consolidation when learning is disabled',()=>{
  e('cycle-enable').checked=true;e('cycle-enable').onchange();e('learn-local').checked=true;
  e('remember-good').click();
  const saved=JSON.stringify([...storageMap]);
  e('remember-review').click();eq(JSON.stringify([...storageMap]),saved);
  const key='genesis.preview.20261214.genesis-adaptive-v1';
  const queue=()=>JSON.parse(storageMap.get(key)).queue;
  eq(queue().length,1);eq(queue()[0].sign,1);
  e('learn-local').checked=false;e('back-live').click();
  e('cycle-mode').value='nrem';e('cycle-mode').onchange();advance(550);
  eq(queue()[0].status,'pending');eq(x.read().rev,0);
  e('learn-local').checked=true;advance(24);
  eq(queue()[0].status,expected?'accepted':'rejected');eq(x.read().rev,expected?1:0);
 });
 test('LLM without GPU keeps SNN',()=>{e('llm-load').click();assert(/WebGPU\/Worker absent/.test(e('llm-status').textContent));});
 }else e('back-live').click();
 test('a single pulse only when the population grows',()=>{
  const capacity=ctx.readOrbeCapacity;
  eq(capacity().pulse,false);
  e('orbe-functions').click();e('orbe-menu-1').click();
  x.configure(100,4,null);eq(capacity().pulse,true);
  eq(capacity().lastResize.before,20);eq(capacity().lastResize.after,100);
  advance(155);eq(capacity().pulsePending,true);eq(e('growth-pending').hidden,false);
  e('drawer-close').click();advance(30);
  eq(capacity().pulsePending,false);eq(capacity().pulse,true);
  assert.match(e('growth-note').textContent,/20 → 100 neurones/);
  advance(120);eq(capacity().pulse,false);eq(e('growth-note').hidden,true);
  const seq=capacity().lastResize.sequence;
  e('growth-replay').click();advance(20);
  eq(capacity().pulseReplay,true);eq(capacity().lastResize.sequence,seq);eq(x.read().n,100);
  advance(130);eq(capacity().pulse,false);
  x.configure(100,8,null);eq(capacity().pulse,false);
  x.configure(20,'q10',null);eq(capacity().pulse,false);
  ctx.matchMedia=()=>({matches:true});
  x.configure(80,4,null);eq(capacity().pulse,false);
  advance(2);eq(e('growth-note').hidden,false);eq(e('growth-replay').hidden,true);
  delete ctx.matchMedia;
  x.configure(20,'q10',null);
 });
 test('external input marked reference, never invented F10',()=>{ctx.updateLLMState({activities:Array(20).fill(1),tokensPerSecond:80});eq(snap(),null);eq(ref().status,'référence');eq(ref().rates,null);});
 test('network resize keeps groups and clears measurement',()=>{x.configure(80,'q10',null);eq(x.read().n,80);eq(snap(),null);eq(ref().faces.length,11);});
 return {preview,expected,passed:results,geometry:ref().audit};
}
console.log(JSON.stringify([tests(false,0),tests(true,0),tests(true,1)],null,2));
