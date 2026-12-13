'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||'index.html','utf8');
const scripts=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
async function test(scripts,assert){
  assert.equal(scripts.length,2);
  const scope={setTimeout,clearTimeout};
  runScripts([scripts[0]],scope);
  const s=scope.GenesisSNN, exp=scope.GenesisExperience, drive=new Uint32Array(20);
  const sourceGraph=scripts[1].match(/const links=(\[\[.*?\]\]);\nconst alpha=(\[.*?\]);/);
  assert.ok(sourceGraph);
  const links=JSON.parse(sourceGraph[1]);
  const alpha=JSON.parse(sourceGraph[2].replace(/(^|\[|,)\./g,(_match,sep)=>sep+"0."));
  const graph=s.matrix(links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),alpha);
  const questionA='Pourquoi une étoile brille ?';
  const a=exp.simulateQuestion(questionA,graph,s);
  const b=exp.simulateQuestion('Comparer une étoile et une planète',graph,s);
  const c=exp.simulateQuestion('Pourquoi la batterie chauffe ?',graph,s);
  assert.equal(a.levels.length,11);
  assert.equal(exp.colors.length,11);
  assert.ok(a.levels.every(x=>Number.isFinite(x)&&x>=0&&x<=1));
  assert.equal(a.spikes,58);
  assert.equal(b.spikes,77);
  assert.equal(c.spikes,62);
  assert.equal(c.levels.filter(x=>x>0).length,11);
  assert.ok(a.cofires>0&&b.cofires>0);
  assert.notDeepEqual(a.levels,b.levels);
  assert.notDeepEqual(a.levels,c.levels);
  assert.deepEqual(a.levels,exp.simulateQuestion(questionA,graph,s).levels);
  assert.deepEqual(a.levels,exp.simulateQuestion(' POURQUOI UNE ÉTOILE BRILLE ! ',graph,s).levels);
  assert.equal(exp.simulateQuestion('???',graph,s),null);
  const cut=exp.simulateQuestion(questionA,new Uint32Array(400),s);
  assert.equal(cut.spikes,53);
  assert.notDeepEqual(a.levels,cut.levels);
  const wedges=exp.outline(a.levels);
  assert.equal(wedges.length,11);
  for(let i=0;i<11;i++){
    const right=wedges[i][2],left=wedges[(i+1)%11][0];
    assert.ok(Math.hypot(right[0]-left[0],right[1]-left[1])<1e-12);
  }
  const store=new Map();
  const storage={getItem:k=>store.get(k),setItem:(k,v)=>store.set(k,v),removeItem:k=>store.delete(k)};
  const mem=exp.makeMemory(storage);
  assert.equal(mem.find('Pourquoi une étoile brille ?').length,0);
  assert.equal(mem.save('Pourquoi une étoile brille ?','useful','Une image a aidé'),true);
  assert.equal(exp.makeMemory(storage).find('Comment une étoile brille ?')[0].note,'Une image a aidé');
  assert.equal(mem.find('Réparer la batterie').length,0);
  assert.equal(mem.save('Pourquoi une étoile brille ?','review'),true);
  assert.equal(mem.count,1);
  assert.equal(mem.forget(),true);
  assert.equal(exp.makeMemory(storage).count,0);
  const blocked=exp.makeMemory({getItem(){throw Error()},setItem(){throw Error()}});
  assert.equal(blocked.save('Pourquoi une étoile brille ?','useful'),false);
  assert.equal(blocked.count,1);
  assert.equal(blocked.persisted,false);
  let prev=s.state0(), weights=s.matrix([[0,1]],[.5]);
  prev[0]=800;drive[0]=400;
  const normal=s.step(weights,prev,drive);
  assert.equal(normal[2],1);assert.equal(normal[0],0);
  prev[1]=200;
  const adapted=s.step(weights,prev,drive);
  assert.equal(adapted[2],0);assert.equal(adapted[0],1048);
  assert.equal(adapted[1],188);
  prev=s.state0();prev[2]=1;prev[4]=1000;drive.fill(0);drive[1]=180;
  assert.equal(s.step(weights,prev,drive)[6],1);
  prev[2]=0;
  assert.equal(s.step(weights,prev,drive)[6],0);
  const cpu=s.create(weights);
  for(let i=0;i<30;i++)cpu.advance(s.STEP,new Uint32Array(20).fill(320));
  assert.equal(cpu.ticks,30);assert.equal(cpu.backend,'JavaScript');
  let closed=false;
  const fallback=s.create(weights,{gpu:{},backendFactory:async()=>({
    run:async()=>{throw Error('device lost')},close:()=>{closed=true}
  })});
  await fallback.ready;assert.equal(fallback.backend,'WebGPU');
  fallback.advance(s.STEP,new Uint32Array(20).fill(320));
  for(let i=0;i<20&&fallback.ticks===0;i++)await Promise.resolve();
  assert.equal(fallback.ticks,1);assert.equal(fallback.backend,'JavaScript');
  assert.equal(fallback.state[0],320);assert.equal(closed,true);
  const noAdapter=s.create(weights,{gpu:{},backendFactory:async()=>{throw Error('no adapter')}});
  await noAdapter.ready;assert.equal(noAdapter.backend,'JavaScript');

  const make=()=>({dataset:{},children:[],classList:{toggle(){},remove(){}},
    append(node){this.children.push(node)}});
  let frames=0,dots=0,pending;
  const ctx=new Proxy({}, {get(o,k){
    if(k==='createRadialGradient')return()=>({addColorStop(){}});
    if(k==='fill')return()=>dots++;
    return o[k]||(()=>{});
  }});
  const els=Object.fromEntries(['cv','controls','status','intensity','val','clean','leave-clean','question-form','question','question-info','experience-note','experience-status','memory-matches','remember-good','remember-review','forget-memory'].map(k=>[k,make()]));
  Object.assign(els.cv,{getContext:()=>ctx,clientWidth:375,clientHeight:535});
  const document={getElementById:k=>els[k],createElement:make,
    querySelectorAll:()=>els.controls.children,body:make()};
  const window={addEventListener(){},localStorage:storage,confirm:()=>true};
  runScripts(scripts,{window,document,navigator:{},devicePixelRatio:2,setTimeout,clearTimeout,
    requestAnimationFrame(fn){pending=fn;frames++}});
  assert.equal(els.controls.children.length,8);
  assert.match(els.status.textContent,/SNN local.*JavaScript/);
  for(let i=0;i<80;i++)pending(100+i*16.66);
  assert.ok(dots>80*420);assert.equal(frames,81);
  assert.equal(els.cv.width,750);assert.equal(els.cv.height,1070);
  els.question.value='Comparer une étoile et une planète';
  els['question-form'].onsubmit({preventDefault(){}});
  assert.match(els['question-info'].textContent,/77 impulsions.*11 faces/);
  assert.equal(store.size,0);
  els['experience-note'].value='Un exemple m’a aidé';
  els['remember-good'].onclick();
  assert.equal(store.size,1);
  assert.match(els['experience-status'].textContent,/1 expérience/);
  els['forget-memory'].onclick();
  assert.equal(store.size,0);
  const beforeQuestionFrame=frames;
  pending(1450);
  assert.equal(frames,beforeQuestionFrame+1);
  els.controls.children.find(x=>x.dataset.mode==='think').onclick();
  window.updateLLMState({mode:'think',activities:Array(20).fill(.25)});
  assert.match(els.status.textContent,/Telemetrie externe/);
  assert.throws(()=>window.updateLLMState({mode:'toString'}),/Unknown mode/);
  els.controls.children[0].onclick();
  assert.match(els.status.textContent,/SNN local/);
  return 'OK: seuil adaptatif, reset, propagation, 30 ticks, repli GPU, 80 images simulées, modes, télémétrie, 11 faces, ablation de la récurrence, mémoire opt-in et effacement.';
}
function runScripts(xs,scope){vm.createContext(scope);for(const x of xs)vm.runInContext(x,scope)}
test(scripts,assert).then(console.log,err=>{console.error(err);process.exitCode=1});
