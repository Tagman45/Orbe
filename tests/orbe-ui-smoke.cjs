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
for(let f=1;f<=160;f++)next(f*17);
assert.equal(el.get('orbe-voice').dataset.speaking,'true');
const first=el.get('orbe-voice-text').textContent;
el.get('question').value='Pourquoi une étoile brille ?';
el.get('question-form').onsubmit({preventDefault(){}});
assert.equal(el.get('orbe-voice-state').textContent,'Mon état sur cette question');
const replay=ctx.readOrbeWidgetSnapshot();
assert.equal(replay.source,'replay');
const copy=ctx.readOrbeWidgetSnapshot();copy.levels[0]=100;assert.notEqual(ctx.readOrbeWidgetSnapshot().levels[0],100);
el.get('back-live').click();assert.equal(el.get('orbe-voice-state').textContent,'En observation');
ctx.updateLLMState({activities:Array(20).fill(1),tokensPerSecond:80});
for(let f=161;f<250;f++)next(f*17);
assert.equal(el.get('orbe-voice-state').textContent,'Télémétrie externe');
el.get('question').value='a';el.get('question-form').onsubmit({preventDefault(){}});
(async()=>{await vm.runInContext('runSnnAgent()',ctx);const decision=el.get('snn-decision').textContent;assert.match(decision,/100 neurones appliqués/);assert.match(el.get('precision-info').textContent,/octets utiles/);console.log(JSON.stringify({first,replay:replay.source,widgetLevels:replay.levels.length,decision,packed:el.get('precision-info').textContent}));})().catch(e=>{console.error(e);process.exitCode=1;});
