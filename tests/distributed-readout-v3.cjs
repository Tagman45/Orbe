'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const V=require('../research/distributed-readout-v3.js');
const ctx={setTimeout,clearTimeout};vm.runInNewContext([...fs.readFileSync('index.html','utf8').matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)][0][1],ctx);
const {GenesisHendecahedron:H,GenesisFaceReadout:F,GenesisSNN:S,GenesisWorld:W}=ctx;
const cfg=JSON.parse(fs.readFileSync('config/network.json','utf8')),modes=JSON.parse(fs.readFileSync('config/modes.json','utf8')).profiles;
const weights=S.matrix(cfg.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),cfg.alpha),h=H.support(Array(11).fill(0)).h;
const P=V.matrix(20261214),reader=V.create(P,H.normals,h),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
assert.deepEqual(P,V.matrix(20261214));assert(P.every(r=>r.every(v=>v>0)));
const zeros=reader.project(Array(20).fill(0));assert(zeros.scores.every(x=>x===0));assert(zeros.position.every(x=>x===0));
assert(Math.hypot(...reader.project(Array(20).fill(.5)).position)<1e-12);
for(let i=0;i<20;i++){const a=Array(20).fill(0);a[i]=1;assert(reader.project(a).scores.every(v=>v>0));}
assert.throws(()=>V.create(P.slice(1),H.normals,h));assert.throws(()=>reader.project(Array(20).fill(2)));
let seed=9;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
let worst=-Infinity;
for(let k=0;k<2000;k++){const a=Array.from({length:20},rand),p=reader.project(a);assert(p.scores.every(x=>x>=0&&x<=1));for(let i=0;i<11;i++){const e=dot(H.normals[i],p.position)-h[i];worst=Math.max(worst,e);assert(e<=1e-10);}}
const corpus=seeds=>seeds.flatMap(seed=>{
 let state=W.blank(20,S),x=seed>>>0,rows=[];
 for(let t=0;t<24;t++){x=(Math.imul(x,1664525)+1013904223)>>>0;const action=Math.floor(x/4294967296*8),frames=[];
  state=W.observe(weights,state,action,{...S,step(w,s,d){const r=S.step(w,s,d);frames.push(r);return r;}},modes);
  rows.push({a:V.activity(frames,1),v2:F.measure(frames,1)});
 }return rows;
});
const train=corpus(Array.from({length:24},(_,i)=>i+1)),test=corpus(Array.from({length:12},(_,i)=>1001+i));
const fit=rows=>{
 const d=rows[0].x.length+1,k=20,M=Array.from({length:d},()=>Array(d+k).fill(0));
 for(const r of rows){const x=[1,...r.x];for(let i=0;i<d;i++)for(let j=0;j<d+k;j++)M[i][j]+=x[i]*(j<d?x[j]:r.a[j-d]);}
 for(let i=1;i<d;i++)M[i][i]+=.001;
 for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[i],M[p]]=[M[p],M[i]];const q=M[i][i];assert(Math.abs(q)>1e-12);for(let j=i;j<d+k;j++)M[i][j]/=q;for(let l=0;l<d;l++)if(l!==i){const z=M[l][i];for(let j=i;j<d+k;j++)M[l][j]-=z*M[i][j];}}
 return x=>Array.from({length:k},(_,j)=>Math.max(0,Math.min(1,dot([1,...x],M.map(r=>r[d+j])))));
};
const evaluate=(name,read)=>{
 const pred=fit(train.map(r=>({a:r.a,x:read(r)})));
 const mae=test.reduce((s,r)=>s+r.a.reduce((q,a,i)=>q+Math.abs(a-pred(read(r))[i]),0),0)/(20*test.length);
 return {name,mae};
};
const comparisons=[evaluate('groups-v2',r=>r.v2),evaluate('dense-v3-seed-20261214',r=>reader.project(r.a).scores),evaluate('position-v3-3d',r=>reader.project(r.a).position)];
const trajectory=reader.trajectory(test.slice(0,24).map(r=>r.a),.5);assert.equal(trajectory[0].velocity,null);
const radius=trajectory.map(p=>Math.hypot(...p.position));const speeds=trajectory.slice(1).map(p=>Math.hypot(...p.velocity));
const baseline=JSON.stringify(weights);assert.equal(JSON.stringify(reader.project(test[0].a)),JSON.stringify(reader.project(test[0].a)));assert.equal(JSON.stringify(weights),baseline);
console.log(JSON.stringify({synthetic:2000,maxPlaneExcess:worst,train:train.length,test:test.length,comparisons,trajectory:{radiusMin:Math.min(...radius),radiusMax:Math.max(...radius),maxSpeed:Math.max(...speeds),clipped:trajectory.filter(x=>x.clipped).length},limitations:['deterministic untrained matrix','20 capacities, not 5120 independent features','3d lossy','no cognitive or policy learning']},null,2));
