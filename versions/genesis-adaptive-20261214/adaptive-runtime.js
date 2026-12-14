/* GENESIS experimental controller. The reference SNN is not replaced. */
(function(root){
'use strict';
const KEY='genesis-adaptive-v1', N=20, cap=(v,l=0,h=1)=>Math.min(h,Math.max(l,v));
const avg=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:0;
const replayDrive=x=>Math.round(220+220*cap(x));
const phaseNames={wake:'Eveil',sort:'Sommeil leger / tri',nrem:'Sommeil profond / rejeu',rem:'Sommeil paradoxal / exploration',check:'Reveil / controle'};
function phaseAt(choice,now,start){
 if(choice==='demo'){const t=((now-start)%220000+220000)%220000;return t<80000?'wake':t<100000?'sort':t<160000?'nrem':t<200000?'rem':'check';}
 if(choice!=='auto')return phaseNames[choice]?choice:'wake';
 const h=new Date(now).getHours();return h>=22&&h<23?'sort':h>=23||h<3?'nrem':h<6?'rem':h<7?'check':'wake';
}
function groups(frame){const copies=frame.length/(N*4);if(!Number.isInteger(copies)||copies<1)throw Error('invalid frame');return Array.from({length:N},(_,g)=>{let s=0;for(let i=0;i<copies;i++)s+=frame[(g*copies+i)*4+2];return cap(s/copies);});}
function metrics(counts){
 const rate=avg(counts);if(counts.length<60)return {rate,m1:null,reason:'fenetre < 60 pas'};
 const x=counts.slice(0,-1),y=counts.slice(1),mx=avg(x),my=avg(y);let v=0,c=0;
 for(let i=0;i<x.length;i++){v+=(x[i]-mx)**2;c+=(x[i]-mx)*(y[i]-my);}
 return {rate,m1:v>1e-8&&counts.filter(q=>q>0).length>=12?c/v:null,reason:v<=1e-8?'activite constante':counts.filter(q=>q>0).length<12?'trop peu de pas actifs':'pente descriptive, entree stimulee'};
}
function validFrames(f){return Array.isArray(f)&&f.length>=2&&f.length<=96&&f.every(r=>Array.isArray(r)&&r.length===N&&r.every(x=>Number.isFinite(x)&&x>=0&&x<=1));}
class Controller{
 constructor(storage,clock=()=>Date.now()){
  this.storage=storage;this.clock=clock;this.start=clock();this.enabled=false;this.choice='auto';this.queue=[];this.serial=0;this.completed=0;this.persisted=false;
  try{const x=JSON.parse(storage?.getItem(KEY)||'null');if(x?.version===1&&Array.isArray(x.queue)){this.queue=x.queue.filter(e=>Number.isSafeInteger(e.id)&&[-1,1].includes(e.sign)&&validFrames(e.frames)&&['pending','claimed','accepted','rejected'].includes(e.status)).slice(-24);this.serial=Math.max(0,...this.queue.map(e=>e.id));this.completed=this.queue.filter(e=>e.status==='accepted').length;this.persisted=true;}}catch{}
  this.reset();
 }
 reset(){this.gain=1;this.local=Array(N).fill(1);this.ema=Array(N).fill(0);this.pred=Array(N).fill(0);this.history=[];this.previousError=null;this.motivation=0;this.ticks=0;this.pulse=0;this.cooldown=0;this.focus=0;this.bursts=0;this.triggered=0;this.inBurst=false;this.phase=null;this.mode=null;this.replay=null;this.replayIndex=0;this.ready=null;this.lastReplayError=null;this.replayErrors=[];this.last='';}
 save(){try{if(!this.storage)return false;this.storage.setItem(KEY,JSON.stringify({version:1,queue:this.queue}));this.persisted=true;return true;}catch{this.persisted=false;return false;}}
 clear(){this.queue=[];this.completed=0;this.reset();return this.save();}
 enqueue(frames,sign){if(!this.enabled||![-1,1].includes(sign)||frames.length<2)return false;const f=frames.slice(0,96).map(groups);if(!validFrames(f))return false;if(this.queue.length>=24){const i=this.queue.findIndex(e=>e.status!=='pending');if(i<0)return false;this.queue.splice(i,1);}this.queue.push({id:++this.serial,sign,frames:f,status:'pending'});this.save();return true;}
 currentPhase(){return phaseAt(this.choice,this.clock(),this.start);}
 sync(mode){const phase=this.currentPhase();if(this.phase!==phase||this.mode!==mode){this.phase=phase;this.mode=mode;this.history=[];this.previousError=null;this.ema.fill(0);this.pred.fill(0);this.pulse=0;this.cooldown=0;this.replay=null;this.replayIndex=0;this.replayErrors=[];this.ready=null;this.inBurst=false;if(phase==='sort'){const pending=this.queue.filter(e=>e.status==='pending').sort((a,b)=>b.sign-a.sign||a.id-b.id);this.queue=[...this.queue.filter(e=>e.status!=='pending'),...pending];if(pending.length)this.save();}}
  if(phase==='nrem'&&!this.replay&&!this.ready){this.replay=this.queue.find(e=>e.status==='pending')||null;this.replayIndex=0;this.replayErrors=[];}
  return phase;
 }
 replayVector(){if(this.phase==='nrem')return this.replay?(this.replayIndex?this.replay.frames[this.replayIndex-1]:Array(N).fill(0)):null;if(this.phase==='rem'){const a=this.queue.filter(e=>e.sign===1&&e.status==='accepted').slice(-2);if(!a.length)return null;const e=a[this.ticks%a.length];return e.frames[Math.floor(this.ticks/a.length)%e.frames.length];}return null;}
 applyDrive(drive,copies,mode){if(!this.enabled)return drive;const p=this.sync(mode),r=this.replayVector();for(let i=0;i<drive.length;i++){const g=Math.floor(i/copies);let v=drive[i]*this.gain*this.local[g];if(p==='wake'&&this.pulse>0&&g===this.focus)v+=90;else if(p==='sort')v*=.55;else if(p==='nrem')v=r?replayDrive(r[g]):v*.35;else if(p==='rem')v=v*.35+(r?220*r[g]:0);else if(p==='check')v*=.8;drive[i]=Math.round(cap(v,0,700));}return drive;}
 observe(frame,mode){if(!this.enabled)return;const p=this.sync(mode),r=groups(frame),rate=avg(r),prior=this.history.slice(-60);this.ticks++;this.history.push(rate);if(this.history.length>240)this.history.shift();
  const mean=avg(prior),sd=Math.sqrt(avg(prior.map(x=>(x-mean)**2)));const above=prior.length>=24&&rate>=Math.max(.15,mean+2*sd);if(above&&!this.inBurst)this.bursts++;this.inBurst=above;
  const errors=r.map((v,i)=>Math.abs(v-this.pred[i])),error=avg(errors),progress=this.previousError===null?0:Math.max(0,this.previousError-error);this.previousError=error;this.motivation=p==='wake'?cap(.45*error+.55*Math.min(1,progress*8)):0;
  for(let i=0;i<N;i++){this.ema[i]=.95*this.ema[i]+.05*r[i];this.pred[i]=.85*this.pred[i]+.15*r[i];}
  if(this.pulse)this.pulse--;if(this.cooldown)this.cooldown--;
  if(p==='wake'&&this.history.length>=24&&this.motivation>.13&&!this.cooldown&&rate<.22){this.focus=errors.indexOf(Math.max(...errors));this.pulse=3;this.cooldown=24;this.triggered++;}
  if(p==='wake'&&this.ticks%24===0){const m=metrics(this.history);let d=.20*(.10-m.rate);if(m.m1!==null&&m.m1>1)d-=.08*Math.min(1,m.m1-1);if(m.rate>.25)d=Math.min(d,-.04);this.gain=cap(this.gain+d,.5,1.25);for(let i=0;i<N;i++)this.local[i]=cap(this.local[i]+.10*(.10-this.ema[i]),.55,1.35);}
  if(p==='nrem'&&this.replay){const expected=this.replay.frames[this.replayIndex];this.replayErrors.push(avg(r.map((v,i)=>Math.abs(v-expected[i]))));if(++this.replayIndex>=this.replay.frames.length){this.lastReplayError=avg(this.replayErrors);this.ready=this.replay;this.replay=null;}}
 }
 claim(){if(!this.enabled||!this.ready||this.currentPhase()!=='nrem')return null;const e=this.ready;this.ready=null;e.status='claimed';this.save();return e;}
 finish(e,ok,note,score=null){if(e.status!=='claimed')return;e.status=ok?'accepted':'rejected';if(ok){this.completed++;if(Number.isFinite(score))e.acceptedScore=score;}this.last=note;this.save();}
 report(){return {phase:this.currentPhase(),enabled:this.enabled,motivation:this.motivation,gain:this.gain,metrics:metrics(this.history),bursts:this.bursts,pulses:this.triggered,focus:this.focus,replaying:this.replay?.id??null,replayIndex:this.replayIndex,queued:this.queue.filter(e=>e.status==='pending').length,completed:this.completed,rejected:this.queue.filter(e=>e.status==='rejected').length,interrupted:this.queue.filter(e=>e.status==='claimed').length,replayError:this.lastReplayError,persisted:this.persisted,last:this.last};}
}
root.GenesisAdaptive=Object.freeze({Controller,groups,metrics,phaseAt,phaseNames,replayDrive});
})(globalThis);
