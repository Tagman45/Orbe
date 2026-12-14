'use strict';
// Ordered directed flag simplices, optionally excluding every reciprocal pair.
function census(graph,strict=false){
 const out=graph.map((row,i)=>new Set([...row].filter(j=>i!==j&&(!strict||!graph[j].has(i)))));
 const counts=[BigInt(out.length)];
 function visit(candidates,d){
  if(!candidates.length||d>11)return;
  counts[d]=(counts[d]??0n)+BigInt(candidates.length);
  if(d<11)for(const j of candidates)visit(candidates.filter(k=>out[j].has(k)),d+1);
 }
 for(const row of out)visit([...row],1);
 return Array.from({length:12},(_,i)=>String(counts[i]??0n));
}
function simulate({seed=42,steps=2000,plastic=true,structured=true}={}){
 const N=10000,K=19,E=N*K;
 let rng=seed>>>0;
 function random(){rng=(Math.imul(1664525,rng)+1013904223)>>>0;return rng/4294967296;}
 const ids=Array.from({length:N},(_,i)=>i);
 for(let i=N-1;i;i--){const j=Math.floor(random()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}
 const sign=new Int8Array(N).fill(1);
 for(const i of ids.slice(0,N/5))sign[i]=-1;
 // Periodic 20 x 20 x 25 lattice, sample 19 of 124 neighbours per target.
 const offsets=[];
 for(let x=-2;x<=2;x++)for(let y=-2;y<=2;y++)for(let z=-2;z<=2;z++){
  const r=Math.hypot(x,y,z);
  if(r)offsets.push([x,y,z,1+Math.round(9*(r-1)/(Math.sqrt(12)-1))]);
 }
 const src=new Uint16Array(E),delay=new Uint8Array(E),w=new Float64Array(E);
 function connect(i,e){
  let j,d;
  do{
   const [x,y,z,t]=offsets[Math.floor(random()*offsets.length)];
   j=(i%20+x+20)%20+20*((Math.floor(i/20)%20+y+20)%20)+400*((Math.floor(i/400)+z+25)%25);
   d=t;
  }while(src.subarray(i*K,(i+1)*K).includes(j));
  src[e]=j;delay[e]=d;w[e]=.5+random();
 }
 src.fill(65535);
 function normalize(i){
  let sum=0;
  for(let e=i*K;e<(i+1)*K;e++)sum+=w[e];
  for(let e=i*K;e<(i+1)*K;e++)w[e]*=K/sum;
 }
 for(let i=0;i<N;i++){for(let e=i*K;e<(i+1)*K;e++)connect(i,e);normalize(i);}
 function measure(threshold){
  const graph=Array.from({length:N},()=>new Set());
  for(let e=0;e<E;e++)if(w[e]>threshold)graph[src[e]].add(Math.floor(e/K));
  return {threshold,directed:census(graph),strict:census(graph,true)};
 }
 const snapshot=()=>[0,1,1.3].map(measure);
 const before=snapshot(),v=new Float64Array(N),adapt=new Float64Array(N);
 const history=Array.from({length:11},()=>new Uint8Array(N));
 const pre=new Float64Array(E),post=new Float64Array(N),decay=Math.exp(-1/20);
 let rewired=0,spikes=0,late=0;
 // Independent drive stream keeps the control paired even after rewiring.
 let driveSeed=seed^12345;
 function noise(){driveSeed=(Math.imul(1664525,driveSeed)+1013904223)>>>0;return driveSeed/4294967296;}
 for(let t=0;t<steps;t++){
  const now=history[t%11];
  for(let i=0;i<N;i++){
   let input=0;
   for(let e=i*K;e<(i+1)*K;e++){
    const j=src[e],arrival=history[(t+11-delay[e])%11][j];
    if(arrival)input+=w[e]*(sign[j]>0?.09:-.36);
   }
   const drive=t<steps*.75&&(structured?i%20===Math.floor(t/10)%20:noise()<.05);
   v[i]=Math.max(0,v[i]*decay+input+(drive?.17:0));
   adapt[i]*=Math.exp(-1/100);
   const fired=now[i]=Number(v[i]>=1+adapt[i]);
   if(fired){v[i]=0;adapt[i]+=.2;spikes++;if(t>=steps*.9)late++;}
   if(!plastic)continue;
   for(let e=i*K;e<(i+1)*K;e++){
    if(sign[src[e]]<0)continue;
    const arrival=history[(t+11-delay[e])%11][src[e]];
    pre[e]*=decay;
    w[e]=Math.max(0,w[e]+.04*fired*pre[e]-.045*arrival*post[i]*decay);
    pre[e]+=arrival;
   }
   post[i]=post[i]*decay+fired;
   if(t%100===99)for(let e=i*K;e<(i+1)*K;e++)if(w[e]<.15){
    connect(i,e);pre[e]=0;rewired++;
   }
   normalize(i);
  }
 }
 let maxError=0;
 for(let i=0;i<N;i++)maxError=Math.max(maxError,Math.abs(w.slice(i*K,(i+1)*K).reduce((a,b)=>a+b)-K));
 return {seed,steps,plastic,structured,N,K,spikes,late,rewired,maxError,before,after:snapshot()};
}
module.exports={census,simulate};
if(require.main===module){
 for(const options of [{plastic:false},{},{structured:false}])console.log(JSON.stringify(simulate(options)));
}
