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
assert.equal(el.get('stat-source').textContent,'Rejeu');
assert.equal(el.get('stat-fired-label').textContent,'Actifs (rejeu)');
assert(Number(el.get('stat-fired').textContent)>0);
const copy=ctx.readOrbeWidgetSnapshot();copy.levels[0]=100;assert.notEqual(ctx.readOrbeWidgetSnapshot().levels[0],100);
el.get('back-live').click();assert.equal(el.get('orbe-voice-state').textContent,'En observation');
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
(async()=>{await vm.runInContext('runSnnAgent()',ctx);const decision=el.get('snn-decision').textContent;assert.match(decision,/100 neurones appliqués/);assert.equal(el.get('stat-neurons').textContent,'100');assert.match(el.get('precision-info').textContent,/octets utiles/);console.log(JSON.stringify({first,replay:replay.source,widgetLevels:replay.levels.length,decision,packed:el.get('precision-info').textContent}));})().catch(e=>{console.error(e);process.exitCode=1;});
