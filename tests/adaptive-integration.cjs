const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..');
const read=p=>fs.readFileSync(path.join(root,p),'utf8');
const html=read('index.html'),rt=read('adaptive-runtime.js'),ui=read('adaptive-ui.js'),worker=read('llm-worker.js');
const source=[...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(x=>x[1]).filter(x=>x.trim());
class Element {
 constructor(){this.textContent='';this.children=[];this.dataset={};this.style={};this.value='';this.disabled=false;this.checked=false;this.clientWidth=393;this.clientHeight=443;this.hidden=false;this.open=false;this.listeners={};this.classList={toggle(){},remove(){},contains(){return false;}};}
 append(...a){this.children.push(...a)} replaceChildren(...a){this.children=a} contains(a){return this.children.includes(a)} setAttribute(k,v){this[k]=v} addEventListener(k,f){(this.listeners[k]??=[]).push(f)} focus(){} blur(){} querySelector(){return new Element()} scrollIntoView(){} setPointerCapture(){} getBoundingClientRect(){return {left:0,top:0}}
 click(){this.onclick?.();for(const f of this.listeners.click||[])f()} getContext(){return new Proxy({},{get:(o,k)=>k==='createRadialGradient'?()=>({addColorStop(){}}):()=>{},set:()=>true});}
}
const el=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(x=>[x[1],new Element()]));
const document={getElementById:id=>{if(!el.has(id))throw Error('missing '+id);return el.get(id)},querySelectorAll:()=>[],createElement:()=>new Element(),body:new Element(),activeElement:null};
const map=new Map(),storage={getItem:k=>map.get(k)??null,setItem:(k,v)=>map.set(k,v),removeItem:k=>map.delete(k)};
let next;const intervals=[],timers=[];
const ctx={document,navigator:{},devicePixelRatio:1,requestAnimationFrame:f=>{next=f},performance:{now:()=>Date.now()},setTimeout:(f)=>{timers.push(f);return timers.length},clearTimeout:()=>{},setInterval:f=>{intervals.push(f);return intervals.length},console,localStorage:storage,addEventListener(){},isSecureContext:true};
const args={window:ctx,globalThis:ctx,document,navigator:ctx.navigator,devicePixelRatio:1,requestAnimationFrame:ctx.requestAnimationFrame,performance:ctx.performance,setTimeout:ctx.setTimeout,clearTimeout:ctx.clearTimeout,setInterval:ctx.setInterval,confirm:()=>true,console};
const extra='return {step:()=>activeSnn.state,config:configure,read:()=>({n,shape:!!shape,revision:model.revision,backend:snnBackend}),capture:()=>capture,draw,mode:()=>mode};';
const x=new Function(...Object.keys(args),source.join('\n')+'\n'+rt+'\nconst GenesisAdaptive=globalThis.GenesisAdaptive;\n'+ui+'\n'+extra)(...Object.values(args));
const results=[];const test=(name,f)=>{assert(f(),name);results.push(name);};
test("initial state",()=>x.read().n===20&&el.get("cycle-badge").textContent==="Cycle inactif");
test("menu switching",()=>{el.get("orbe-menu-4").click();if(el.get("orbe-panel-4").hidden||!el.get("orbe-panel-3").hidden)return false;el.get("orbe-menu-5").click();return el.get("orbe-panel-4").hidden&&!el.get("orbe-panel-5").hidden});
test("live frame loop",()=>{for(let f=1;f<=160;f++)next(f*17);return Number(el.get("stat-fired").textContent)>0});
test("enable cycle",()=>{el.get("cycle-enable").checked=true;el.get("cycle-enable").onchange();el.get("cycle-mode").value="wake";el.get("cycle-mode").onchange();for(let f=161;f<450;f++)next(f*17);for(const fn of intervals)fn();return /Controle actif/.test(el.get("cycle-status").textContent)&&/Eveil/.test(el.get("cycle-badge").textContent)});
test("enqueue approved trace",()=>{el.get("question").value=process.env.GENESIS_ACCEPTED==="1"?"Comment une batterie stocke-t-elle l'énergie ?":"Pourquoi une étoile brille ?";el.get("question-form").onsubmit({preventDefault(){}});el.get("learn-local").checked=true;el.get("remember-good").click();el.get("remember-good").click();return JSON.parse(map.get("genesis-adaptive-v1")).queue.length===1&&x.read().revision===0});
test("sleep replay",()=>{el.get("back-live").click();el.get("cycle-mode").value="nrem";el.get("cycle-mode").onchange();for(let f=450;f<1000;f++){next(f*17);while(timers.length)timers.shift()();}for(const fn of intervals)fn();const q=JSON.parse(map.get("genesis-adaptive-v1")).queue;return q.length===1&&["accepted","rejected"].includes(q[0].status)});
test("no GPU fallback",()=>{el.get("llm-load").click();return /WebGPU\/Worker absent/.test(el.get("llm-status").textContent)});
test("zoom",()=>{el.get("zoom-in").click();return el.get("zoom-value").textContent==="125 %"});
test("face tap inspection",()=>{ctx.GenesisInspect.face(6);return el.get("edu-inspector").open});
test("capture with cycle enabled",()=>{el.get("capture-spikes").click();return !!x.capture()});
test("consolidation decision and revision",()=>{const accept=process.env.GENESIS_ACCEPTED==="1";const q=JSON.parse(map.get("genesis-adaptive-v1")).queue[0];return q.status===(accept?"accepted":"rejected")&&x.read().revision===(accept?1:0);});
new Function(worker); // syntax only: no inference or device access
console.log(JSON.stringify({passed:results,finalState:x.read(),cycle:el.get("cycle-status").textContent,stored:JSON.parse(map.get("genesis-adaptive-v1")||"null")?.queue?.map(e=>({status:e.status,id:e.id})),llmWorkerSyntax:"PASS"},null,2));
