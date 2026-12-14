/* Experimental v3 readout; no access to weights, DOM or input text. */
(function(host){
'use strict';
const CAP=20,F=11;
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
function matrix(seed=20261214){
 if(!Number.isInteger(seed)||seed<0||seed>0xffffffff)throw RangeError('seed');
 let x=seed>>>0;
 const next=()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;};
 return Array.from({length:F},()=>{const r=Array.from({length:CAP},()=>.01+next()**4),s=r.reduce((a,b)=>a+b,0);return r.map(v=>v/s);});
}
function check(P,normals,h){
 if(!Array.isArray(P)||P.length!==F||P.some(r=>!Array.isArray(r)||r.length!==CAP||r.some(v=>!Number.isFinite(v)||v<=0)||Math.abs(r.reduce((a,b)=>a+b,0)-1)>1e-10))throw Error('11 positive normalized rows of 20 weights required');
 if(normals.length!==F||h.length!==F||normals.some(n=>n.length!==3||n.some(v=>!Number.isFinite(v))||Math.abs(Math.hypot(...n)-1)>1e-8)||h.some(v=>!Number.isFinite(v)||v<=0))throw Error('invalid halfspaces');
}
function activity(frames,copies){
 if(!Array.isArray(frames)||!frames.length||!Number.isSafeInteger(copies)||copies<1)throw Error('window');
 const counts=Array(CAP).fill(0);
 for(const frame of frames){
  if(frame.length===CAP*4){for(let i=0;i<CAP;i++){const v=frame[i*4+2],x=Math.round(v*copies);if(!Number.isFinite(v)||v<0||v>1||x<0||x>copies)throw Error('projected spike');counts[i]+=x;}}
  else if(frame.length===CAP*4*copies){for(let i=0;i<CAP;i++)for(let j=0;j<copies;j++){const v=frame[(i*copies+j)*4+2];if(v!==0&&v!==1)throw Error('spike');counts[i]+=v;}}
  else throw Error('frame size');
 }
 return counts.map(x=>x/(frames.length*copies));
}
function create(P,normals,h){
 check(P,normals,h);
 const rows=P.map(r=>r.slice()),ns=normals.map(n=>n.slice()),hs=h.slice();
 function project(a){
  if(!Array.isArray(a)||a.length!==CAP||a.some(v=>!Number.isFinite(v)||v<0||v>1))throw Error('20 rates in [0,1]');
  const energy=mean(a),scores=rows.map(r=>dot(r,a)),center=mean(scores);
  // Remove common-mode response; equal scores must not induce a direction.
  const directional=Array.from({length:3},(_,j)=>ns.reduce((s,n,i)=>s+n[j]*(scores[i]-center),0));
  const unconstrained=directional.map(v=>v/F*4);
  // Radial clipping only if outside. No artificial noise, floor or centering after a step.
  let factor=1;for(let i=0;i<F;i++){const v=dot(ns[i],unconstrained);if(v>hs[i])factor=Math.min(factor,hs[i]/v);}
  const position=unconstrained.map(v=>v*factor);
  return {schema:3,activity:a.slice(),scores,position,meanSpikeRate:energy,clipped:factor<1};
 }
 function trajectory(windows,stepSeconds){
  if(!Number.isFinite(stepSeconds)||stepSeconds<=0)throw Error('simulation timestep');
  let previous=null;return windows.map((a,i)=>{const p=project(a);const velocity=previous?p.position.map((v,j)=>(v-previous[j])/stepSeconds):null;previous=p.position;return {...p,simulationTime:i*stepSeconds,velocity};});
 }
 return Object.freeze({project,trajectory});
}
const api=Object.freeze({matrix,activity,create});
if(typeof module==='object'&&module.exports)module.exports=api;else host.GenesisDistributedReadout=api;
})(globalThis);
