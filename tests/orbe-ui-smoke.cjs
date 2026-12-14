// LEGACY: assertions du rendu historique; ne pas utiliser pour valider l'interface actuelle.
// Contrat actif : tests/orbe-eleven-faces.cjs et tests/genesis-preview-browser.cjs.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||require('node:path').join(__dirname,'../index.html'),'utf8');
class Element {
 constructor(){this.textContent='';this.children=[];this.dataset={};this.style={};this.value='';this.disabled=false;this.checked=false;this.clientWidth=390;this.clientHeight=290;this.classList={toggle(){},remove(){}};}
 append(...a){this.children.push(...a)} setAttribute(k,v){this[k]=v} addEventListener(){} focus(){} querySelector(){return new Element()}
 click(){this.onclick?.()} getContext(){return new Proxy({},{get:(o,k)=>k==='createRadialGradient'?()=>({addColorStop(){}}):()=>{},set:()=>true});}
}
const el=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(x=>[x[1],new Element()]));
let next;
const document={getElementById:id=>{if(!el.has(id))throw Error('missing '+id);return el.get(id)},querySelectorAll:()=>[],createElement:()=>new Element(),body:new Element()};
const ctx={document,navigator:{},devicePixelRatio:1,requestAnimationFrame:f=>{next=f},performance,setTimeout,clearTimeout,console};
ctx.window=ctx;ctx.addEventListener=()=>{};
for(const m of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g))vm.runInNewContext(m[1],ctx);
assert.equal(el.get('stat-neurons').textContent,'20');
const scene=html.indexOf('class="orbe-scene"'),zoomBar=html.indexOf('class="zoom-bar"');
const form=html.indexOf('id="question-form"'),voice=html.indexOf('id="orbe-voice"'),menu=html.indexOf('class="orbe-menu"');
assert(scene<zoomBar&&zoomBar<form&&form<voice&&voice<menu);
assert.equal((html.slice(zoomBar,form).match(/>100 %</g)||[]).length,1);
assert.match(html.slice(0,scene),/\.orbe-stats\{position:absolute;/);
assert.equal(el.get('orbe-voice').dataset.view||'direct','direct');
const flat=ctx.GenesisExperience.selfMesh(Array(11).fill(0));
const levels=Array(11).fill(0);levels[6]=1;
const mesh=ctx.GenesisExperience.selfMesh(levels);
assert.equal(mesh.faces.length,44);
const edges=new Map();
for(const f of mesh.faces)for(let i=0;i<3;i++){const k=[f.v[i],f.v[(i+1)%3]].sort((a,b)=>a-b).join(',');edges.set(k,(edges.get(k)||0)+1);}
assert([...edges.values()].every(v=>v===2),'mesh must be closed');
assert(Math.hypot(...mesh.vertices[15])>Math.hypot(...flat.vertices[15]));
assert.equal(JSON.stringify(mesh.vertices[7]),JSON.stringify(flat.vertices[7]));
el.get('orbe-menu-2').click();assert.equal(el.get('orbe-panel-2').hidden,false);
assert.equal(el.get('orbe-panel-1').hidden,true);
el.get('orbe-menu-1').click();assert.equal(el.get('orbe-panel-2').hidden,true);
assert.equal(el.get('orbe-panel-1').hidden,false);
el.get('zoom-in').click();assert.equal(el.get('zoom-value').textContent,'125 %');
for(let i=0;i<12;i++)el.get('zoom-in').click();
assert.equal(el.get('zoom-value').textContent,'300 %');
el.get('zoom-reset').click();assert.equal(el.get('zoom-value').textContent,'100 %');

assert.equal(el.get('stat-fired').textContent,'—');
assert.equal(el.get('stat-source').textContent,'Direct');
for(let f=1;f<=160;f++)next(f*17);
assert(Number(el.get('stat-fired').textContent)>0);

assert.equal(el.get('orbe-voice').dataset.speaking,'true');
const first=el.get('orbe-voice-text').textContent;
vm.runInContext(`resetVoiceWindow();for(let i=0;i<12;i++){
  const sample=new Uint32Array(80);sample[2]=1;recordSpike(sample);
}`,ctx);
assert.equal(el.get('stat-fired').textContent,'1'); // repeat spikes count as one neuron
vm.runInContext(`for(let i=0;i<12;i++)recordSpike(new Uint32Array(80));`,ctx);
assert.equal(el.get('stat-fired').textContent,'0'); // a measured silent window is not missing

el.get('question').value='Pourquoi une étoile brille ?';
el.get('question-form').onsubmit({preventDefault(){}});
assert.equal(el.get('orbe-voice-state').textContent,'Mon état sur cette question');
const replay=ctx.readOrbeWidgetSnapshot();
assert.equal(replay.source,'replay');
assert.match(el.get('question-result').textContent,/Zones les plus actives/);
assert.equal(el.get('orbe-voice').dataset.view,'replay');
assert.equal(el.get('orbe-replay-actions').hidden,false);
el.get('zoom-in').click();assert.deepEqual(ctx.readOrbeWidgetSnapshot().levels,replay.levels);
assert.equal(el.get('stat-source').textContent,'Rejeu');
assert.equal(el.get('stat-fired-label').textContent,'Actifs (rejeu)');
assert(Number(el.get('stat-fired').textContent)>0);
const copy=ctx.readOrbeWidgetSnapshot();copy.levels[0]=100;assert.notEqual(ctx.readOrbeWidgetSnapshot().levels[0],100);
el.get('back-live').click();assert.equal(el.get('orbe-voice-state').textContent,'En observation');
assert.equal(el.get('orbe-replay-actions').hidden,true);
assert.equal(el.get('orbe-voice').dataset.view,'direct');
ctx.updateLLMState({activities:Array(20).fill(1),tokensPerSecond:80});
for(let f=161;f<250;f++)next(f*17);
assert.equal(el.get('orbe-voice-state').textContent,'Télémétrie externe');
assert.equal(el.get('stat-source').textContent,'Externe');
assert.equal(el.get('stat-fired').textContent,'—');
vm.runInContext("configure(5120,'q10',null)",ctx);
assert.equal(el.get('stat-neurons').textContent.replace(/\s/g,''),'5120');
assert.equal(el.get('stat-fired').textContent,'—');
vm.runInContext("configure(20,'q10',null)",ctx);
el.get('question').value='a';el.get('question-form').onsubmit({preventDefault(){}});
(async()=>{await el.get('world-train').onclick();assert.equal(el.get('world-compare').disabled,false);
el.get('world-predict').onclick();
assert.equal(el.get('world-readout').children.at(-1).children.at(-1).children[0].textContent,'Observé : En attente');
el.get('world-compare').onclick();assert.match(el.get('world-explanation').textContent,/Erreur moyenne/);
assert.match(el.get('world-readout').children.at(-1).children.at(-1).children[0].textContent,/Observé : .+ %/);
await vm.runInContext('runSnnAgent()',ctx);const decision=el.get('snn-decision').textContent;assert.match(decision,/100 neurones appliqués/);assert.equal(el.get('stat-neurons').textContent,'100');assert.match(el.get('precision-info').textContent,/octets utiles/);console.log(JSON.stringify({first,replay:replay.source,widgetLevels:replay.levels.length,decision,packed:el.get('precision-info').textContent}));})().catch(e=>{console.error(e);process.exitCode=1;});
