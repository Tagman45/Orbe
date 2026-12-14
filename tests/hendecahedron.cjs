const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const H=require('../research/hendecahedron.js');
const root=path.join(__dirname,'..');
const source=[...fs.readFileSync(path.join(root,'index.html'),'utf8').matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)][0][1],ctx={};
new Function('globalThis',source)(ctx);
const {GenesisSNN:S,GenesisDiagnostics:D,GenesisExperience:E}=ctx;
let count=0,minArea=Infinity,minWitness=Infinity,maxResidual=0,minV=Infinity,maxV=0;
function check(r){const a=H.audit(H.mesh(r));assert.equal(a.F,11);assert.equal(a.euler,2);count++;minArea=Math.min(minArea,a.minArea);minWitness=Math.min(minWitness,a.minWitness);maxResidual=Math.max(maxResidual,a.maxResidual);minV=Math.min(minV,a.V);maxV=Math.max(maxV,a.V);return a;}
const zero=check(Array(11).fill(0)),full=check(Array(11).fill(1));assert(full.volume>zero.volume);
for(let mask=0;mask<2048;mask++)check(Array.from({length:11},(_,i)=>(mask>>i)&1));
let seed=20261214;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
for(let i=0;i<2048;i++)check(Array.from({length:11},rand));
for(let i=0;i<11;i++)check(Array.from({length:11},(_,j)=>+(i===j)));
for(const delta of [0,1e-14,1e-12,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4])for(let i=0;i<11;i++)for(const level of [0,.5,1])check(Array.from({length:11},(_,j)=>j===i?Math.max(0,Math.min(1,level+(level===1?-delta:delta))):level));
for(const bad of [[],Array(11).fill(NaN),Array(11).fill(-1),Array(11).fill(1.1)])assert.throws(()=>H.mesh(bad));
const synthetic=count;
const links=[[2,3,14],[1,3,13],[1,4,5,6,9,10,11,12,13,15,18,19,20],[3,6],[3,9],[3,4,7,8,13],[9],[6],[5,7],[12],[13],[10],[1,2,6,11,14,15],[1,2],[3],[17],[16],[3],[20],[19]];
const alpha=[.1,.1,.5,.5,.1,.5,.1,.1,.1,.1,.5,.1,.5,.1,.1,.01,.01,.1,.01,.01],edges=[];
links.forEach((ls,i)=>ls.forEach(j=>edges.push([i,j-1])));const w=S.matrix(edges,alpha);
const qs=["Pourquoi une étoile brille ?","Bonjour","Explique la criticité","Quelle est la capitale de la France ?","Qu'est-ce qu'un neurone ?","Sommeil et mémoire","WebGPU et Qwen","Comment fonctionne un réseau ?","abc","Calculer 2+2","Qu'est-ce que la curiosité ?","Dessine une orbe","Comment fonctionne la photosynthèse ?","Les synapses et les spikes","L'apprentissage neuronal"];
const rows=[];for(const n of [20,80,320]){const weights=n===20?w:D.expand(w,n/20);for(const q of qs){const result=E.simulateQuestion(q,weights,S);const a=check(result.rates);rows.push({n,volume:a.volume,signature:H.support(result.rates).H.join(',')});}}
let state=S.state0(20),frames=[],windows=0;for(let t=0;t<2400;t++){const mode=Math.floor(t/400)%3;state=S.step(w,state,Uint32Array.from({length:20},(_,i)=>(i+mode)%5<2?350:60));frames.push(state);if(frames.length===12){check(E.liveRates(frames));windows++;frames=[];}}
assert.deepEqual(H.support(E.simulateQuestion(qs[0],w,S).rates),H.support(E.simulateQuestion(qs[0],w,S).rates));
console.log(JSON.stringify({synthetic,questions:rows.length,liveWindows:windows,total:count,minArea,minWitness,maxResidual,minV,maxV,distinct20:new Set(rows.filter(r=>r.n===20).map(r=>r.signature)).size,allDistinct:new Set(rows.map(r=>r.signature)).size,questionVolume:[Math.min(...rows.map(r=>r.volume)),Math.max(...rows.map(r=>r.volume))]},null,2));
