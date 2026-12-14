'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('index.html','utf8'),ctx={setTimeout,clearTimeout};
vm.runInNewContext([...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)][0][1],ctx);
const {GenesisSNN:S,GenesisExperience:E,GenesisFaceReadout:F,GenesisHendecahedron:H,GenesisWorld:W}=ctx;
const cfg=JSON.parse(fs.readFileSync('config/network.json','utf8')),modes=JSON.parse(fs.readFileSync('config/modes.json','utf8')).profiles;
const weights=S.matrix(cfg.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),cfg.alpha);
const rows=[];
for(const q of ['Pourquoi une étoile brille ?','Comparer une étoile et une planète','Pourquoi la batterie chauffe ?']){
 const a=E.simulateQuestion(q,weights,S),b=E.simulateQuestion(q,new Uint32Array(weights.length),S);
 const ra=F.measure(a.frames,1),rb=F.measure(b.frames,1),diff=ra.filter((v,i)=>v!==rb[i]).length;
 assert(diff>0);assert.equal(JSON.stringify(a.frames),JSON.stringify(E.simulateQuestion(q,weights,S).frames));
 assert.equal(H.audit(H.mesh(ra)).F,11);rows.push({question:q,spikes:a.spikes,withoutRecurrence:b.spikes,changedGroups:diff});
}
let env=W.blank(20,S),windows=[];
for(let i=0;i<100;i++){
 const frames=[],proxy={...S,step(w,s,d){const t=S.step(w,s,d);frames.push(t);return t;}};
 env=W.observe(weights,env,i%8,proxy,modes);windows.push(F.measure(frames,1));
}
const avg=Array.from({length:11},(_,i)=>windows.reduce((a,r)=>a+r[i],0)/windows.length);
const variance=avg.map((v,i)=>windows.reduce((a,r)=>a+(r[i]-v)**2,0)/(windows.length-1));
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const area=(m,f)=>{const a=m.vertices[f.v[0]];let sum=0;for(let i=1;i<f.v.length-1;i++){const u=m.vertices[f.v[i]].map((x,j)=>x-a[j]),v=m.vertices[f.v[i+1]].map((x,j)=>x-a[j]);sum+=Math.hypot(...cross(u,v))/2;}return sum;};
let counter=null;for(let k=0;k<11&&!counter;k++){const r=Array(11).fill(0);r[k]=1;const m=H.mesh(r),areas=m.faces.map(f=>area(m,f));for(let j=0;j<11;j++)if(r[k]>r[j]&&areas[k]<areas[j]){counter={highRateFace:k,lowRateFace:j,rates:r,areas};break;}}
assert(counter,'area is not a monotone measure of rate');
console.log(JSON.stringify({deterministic:true,ablationChangesFaces:true,rows,windows:100,mean:avg,variance,areaCounterexample:counter},null,2));
