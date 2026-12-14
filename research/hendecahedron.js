/* GENESIS research: 11 exact half-spaces, rational vertices, honest activity mapping.
   Floating point is used only for the support quantization and rendering/diagnostics.
   No dependency, no neural engine mutation. */
(function(root){
'use strict';
const N=11,SCALE=10000,GAIN=.6;
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const plus=(a,b)=>a.map((v,i)=>v+b[i]),minus=(a,b)=>a.map((v,i)=>v-b[i]),mul=(a,s)=>a.map(v=>v*s);
const abs=a=>a<0n?-a:a;
function gcd(a,b){a=abs(a);b=abs(b);while(b!==0n){const t=a%b;a=b;b=t;}return a;}
const ring=[[90,0,45],[28,85,45],[-72,53,45],[-72,-53,45],[28,-85,45]];
const directions=Object.freeze(ring.concat(ring.map(a=>a.map(v=>-v)),[[0,0,100]]).map(a=>Object.freeze(a)));
const lens=directions.map(a=>Math.hypot(...a));
const normals=Object.freeze(directions.map((a,i)=>Object.freeze(mul(a,1/lens[i]))));
const ints=directions.map(a=>a.map(BigInt));
const triples=[];
for(let i=0;i<N;i++)for(let j=i+1;j<N;j++)for(let k=j+1;k<N;k++){
 const a=ints[i],b=ints[j],c=ints[k],p=cross(b,c),q=cross(c,a),s=cross(a,b),d=dot(a,p);
 if(d!==0n)triples.push({i,j,k,p,q,s,d});
}
const bases=ints.map(n=>{const u=cross(n[0]===0n&&n[1]===0n?[1n,0n,0n]:[0n,0n,1n],n);return [u,cross(n,u)];});
function support(rates){
 if(!rates||rates.length!==N||Array.from(rates).some(x=>!Number.isFinite(x)||x<0||x>1))throw RangeError('11 measured rates in [0,1] required');
 const H=Array.from(rates,(x,i)=>Math.round(SCALE*lens[i]*(1+GAIN*Math.sqrt(x))));
 return {H,h:H.map((x,i)=>x/(SCALE*lens[i]))};
}
function rational(p,d){
 if(d<0n){p=mul(p,-1n);d=-d;}
 const g=p.reduce((a,b)=>gcd(a,b),d);
 return {p:p.map(x=>x/g),d:d/g};
}
const key=v=>v.p.join(',')+'/'+v.d;
const half=(x,y)=>(y>0n||(y===0n&&x>=0n))?0:1;
function mesh(rates){
 const {H,h}=support(rates),B=H.map(BigInt),map=new Map();
 for(const {i,j,k,p,q,s,d} of triples){
  const v=rational(plus(plus(mul(p,B[i]),mul(q,B[j])),mul(s,B[k])),d);
  if(ints.some((n,id)=>dot(n,v.p)>B[id]*v.d))continue;
  map.set(key(v),v);
 }
 const exact=[...map.values()],vertices=exact.map(v=>v.p.map(x=>Number(x)/Number(v.d)/SCALE));
 const faces=ints.map((n,i)=>{
  const [u,w]=bases[i];
  const vs=exact.map((v,j)=>({v,j})).filter(({v})=>dot(n,v.p)===B[i]*v.d).map(({v,j})=>({j,x:dot(u,v.p),y:dot(w,v.p)}));
  if(vs.length<3)throw Error('missing face F'+i);
  vs.sort((a,b)=>{const h=half(a.x,a.y)-half(b.x,b.y);if(h)return h;const c=a.x*b.y-a.y*b.x;return c>0n?-1:c<0n?1:0;});
  return {i,v:vs.map(v=>v.j),normal:[...normals[i]],h:h[i]};
 });
 return {vertices,faces,h,H,exact};
}
function audit(m){
 const {vertices,faces,h,H,exact}=m,B=H.map(BigInt),edges=new Map(),used=new Set();
 let maxResidual=0,maxOutside=0,minArea=Infinity,volume=0,minWitness=Infinity;
 if(faces.length!==N||new Set(faces.map(f=>f.i)).size!==N||faces.some((f,i)=>f.i!==i))throw Error('face count or identity');
 if(new Set(exact.map(key)).size!==exact.length)throw Error('duplicate vertex');
 for(const v of exact)if(ints.some((n,i)=>dot(n,v.p)>B[i]*v.d))throw Error('exact outside vertex');
 for(const p of vertices)for(let i=0;i<N;i++)maxOutside=Math.max(maxOutside,dot(normals[i],p)-h[i]);
 for(const f of faces){
  if(f.v.length<3||new Set(f.v).size!==f.v.length)throw Error('invalid polygon F'+f.i);
  const i=f.i,n=normals[i],witness=mul(n,h[i]),nn=dot(ints[i],ints[i]);
  for(let j=0;j<N;j++)if(j!==i){
   if(B[j]*nn<=B[i]*dot(ints[j],ints[i]))throw Error('not strictly active');
   minWitness=Math.min(minWitness,h[j]-dot(normals[j],witness));
  }
  let area=0;const p0=vertices[f.v[0]];
  for(let k=0;k<f.v.length;k++){
   const a=f.v[k],b=f.v[(k+1)%f.v.length];used.add(a);
   const v=exact[a];
   if(dot(ints[i],v.p)!==B[i]*v.d)throw Error('exact planarity');
   maxResidual=Math.max(maxResidual,Math.abs(dot(n,vertices[a])-h[i]));
   const edge=a<b?a+':'+b:b+':'+a,old=edges.get(edge)||{count:0,orientation:0};
   old.count++;old.orientation+=a<b?1:-1;edges.set(edge,old);
   if(k>=1&&k<f.v.length-1){
    const c=vertices[f.v[k+1]],p=vertices[a],s=dot(n,cross(minus(p,p0),minus(c,p0)))/2;
    if(s< -1e-10)throw Error('inverted triangle');
    area+=s;volume+=dot(p0,cross(p,c))/6;
   }
  }
  minArea=Math.min(minArea,area);
 }
 const V=vertices.length,E=edges.size,F=faces.length,euler=V-E+F;
 if(used.size!==V||[...edges.values()].some(e=>e.count!==2||e.orientation!==0)||euler!==2||maxResidual>1e-10||maxOutside>1e-10||minArea<=1e-10||volume<=0||minWitness<=0)throw Error('geometry invariant failed');
 return {V,E,F,euler,maxResidual,maxOutside,minArea,volume,minWitness};
}
const api=Object.freeze({directions,normals,SCALE,GAIN,support,mesh,audit});
if(typeof module==='object'&&module.exports)module.exports=api;else root.GenesisHendecahedron=api;
})(globalThis);
