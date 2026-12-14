/* Bridge to reference SNN. Loaded after the original classic script. */
(function(){
'use strict';
const el=id=>document.getElementById(id),ctl=new GenesisAdaptive.Controller(storage);
let worker=null,request=0,timer=null,job='',loaded=false,settling=false;
const status=t=>{el('llm-status').textContent=t;};
const log=t=>{el('cycle-status').textContent=t;};
const fixed=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
const enabled=()=>ctl.enabled&&!shape&&!external&&!capture;
function report(){
 const r=ctl.report();const lines=[GenesisAdaptive.phaseNames[r.phase],ctl.enabled?'Controle actif':'Controle inactif',shape?'Relecture de question : controle suspendu':'',external?'Telemetrie externe : controle suspendu':'',capture?'Capture de reference : controle suspendu':'', 'Motivation algorithmique '+fixed(r.motivation),'Gain des entrees '+fixed(r.gain),'Activite '+fixed(r.metrics.rate*100,1)+' % · m1 '+fixed(r.metrics.m1)+' ('+r.metrics.reason+')','Pics collectifs observes '+r.bursts+' · impulsions motivees programmees '+r.pulses,'File '+r.queued+' · accepte '+r.completed+' · refuse '+r.rejected+' · interrompu '+r.interrupted,r.replaying===null?'Aucun rejeu en cours':'Rejeu #'+r.replaying+' · pas '+r.replayIndex,'Erreur descriptive de rejeu '+fixed(r.replayError),r.persisted?'File sauvegardee localement':'Persistance non confirmee',r.queued&&n!==20?'Consolidation des poids : revenir a 20 neurones Q10 et rayon d’origine.':'',r.last];
 log(lines.filter(Boolean).join('\n'));
 el('cycle-badge').textContent=ctl.enabled?GenesisAdaptive.phaseNames[r.phase]:'Cycle inactif';
}
function replayScore(weights,frames){
 let state=SNN.state0(20),err=0;for(let t=0;t<frames.length;t++){
  const prev=t?frames[t-1]:Array(20).fill(0);const drive=Uint32Array.from(prev,x=>GenesisAdaptive.replayDrive(x));
  state=SNN.step(weights,state,drive);const got=GenesisAdaptive.groups(state);err+=got.reduce((a,x,i)=>a+Math.abs(x-frames[t][i]),0)/20;
 }return err/frames.length;
}
function safetyProbe(w){let state=SNN.state0(20),sum=0;for(let t=0;t<96;t++){state=SNN.step(w,state,Uint32Array.from({length:20},(_,i)=>(i+t)%7===0?395:147));sum+=GenesisAdaptive.groups(state).reduce((a,b)=>a+b,0)/20;}return sum/96;}
function consolidate(e){
 if(!el('learn-local').checked){e.status='pending';ctl.save();return;}
 if(!ctl.queue.includes(e)||ctl.currentPhase()!=='nrem'||!enabled()||n!==20||target!==null||precision!=='q10'||el('snn-decide').disabled){ctl.finish(e,false,'Consolidation interrompue : configuration modifiee.');return;}
 try{
  if(e.sign<0){ctl.finish(e,false,'Experience a revoir : trace rejouee, aucun renforcement.');return;}
  const frames=e.frames.map(r=>Float32Array.from({length:80},(_,i)=>i%4===2?r[Math.floor(i/4)]:0));
  const change=G.learnLinks(defaultWeights,model,frames,e.sign);
  if(!change.changed){ctl.finish(e,false,'Aucun lien eligible.');return;}
  const old=G.trainedBase(defaultWeights,model),next=G.trainedBase(defaultWeights,change.model);
  const before=replayScore(old,e.frames),after=replayScore(next,e.frames),radius=G.radius(next),rate0=safetyProbe(old),rate1=safetyProbe(next);
  const useful=after<before-1e-6;
  const protectedTraces=ctl.queue.filter(x=>x.id!==e.id&&x.status==='accepted'&&x.sign===1);
  const retained=protectedTraces.every(x=>replayScore(next,x.frames)<=Math.min(replayScore(old,x.frames),Number.isFinite(x.acceptedScore)?x.acceptedScore:Infinity)+.02);
  const detail='MAE '+fixed(before)+' → '+fixed(after)+' · rho '+fixed(radius)+' · activite sonde '+fixed(rate0)+' → '+fixed(rate1);
  if(!useful||!retained||!Number.isFinite(radius)||radius>Math.max(1.25,G.radius(old))||Math.abs(rate1-rate0)>.05||rate1>.35){ctl.finish(e,false,'Candidat refuse. '+detail);return;}
  if(!memory.guard(old,next,SNN).ok){ctl.finish(e,false,'Un souvenir utile changerait trop. Poids conservés.');return;}
  const previous=model;
  if(!G.saveLearning(storage,change.model)){ctl.finish(e,false,'Poids non modifies : stockage indisponible.');return;}
  try{model=change.model;configure(n,formatSetting,target);}catch(err){model=previous;const rollback=G.saveLearning(storage,previous);try{configure(n,formatSetting,target);}catch{}throw Error('Echec application; restauration stockage '+rollback+' : '+err);}
  showLearning('Consolidation experimentale locale.');ctl.finish(e,true,'Candidat applique (objectif de rejeu, pas memoire semantique). '+detail,after);
 }catch(e2){ctl.finish(e,false,'Consolidation interrompue : '+String(e2?.message||e2));}
}
function observe(state){if(!enabled())return;ctl.observe(state,mode);if(el('learn-local').checked&&!settling&&n===20&&target===null&&precision==='q10'&&!el('snn-decide').disabled){const e=ctl.claim();if(e){settling=true;setTimeout(()=>{try{consolidate(e);}finally{settling=false;report();}},0);}}}
function deferFeedback(result){if(!ctl.enabled)return false;if(!trainedThisQuestion&&shape){const ok=ctl.enqueue(shape.frames,result==='useful'?1:-1);if(ok)trainedThisQuestion=true;showLearning(ok?'Retour mis en file pour le sommeil profond.':'File pleine ou trace indisponible ; aucun poids modifie.');report();}return true;}
function driveHook(d,copies){if(!enabled())return false;ctl.applyDrive(d,copies,mode);return true;}
window.GenesisPilot={observe,drive:driveHook,deferFeedback,clearQueue:()=>{ctl.clear();report();},preferCPU:()=>!!worker||ctl.enabled,isAdaptive:()=>ctl.enabled,reset:()=>ctl.reset(),llmState:()=>loaded?'LLM local charge':worker?'LLM en chargement':'aucun LLM connecte'};
el('cycle-enable').onchange=()=>{ctl.enabled=el('cycle-enable').checked;ctl.reset();policyEpoch++;interruptCapture('controle adaptatif modifie');report();};
el('cycle-mode').onchange=()=>{ctl.choice=el('cycle-mode').value;ctl.start=Date.now();ctl.reset();policyEpoch++;interruptCapture('phase modifiee');report();};
el('cycle-direct').onclick=()=>{if(shape)backLive.click();report();};
el('cycle-clear').onclick=()=>{if(confirm('Effacer seulement la file de rejeu adaptative ?')){ctl.clear();report();}};
el('cycle-badge').onclick=()=>{if(el('orbe-panel-4').hidden)el('orbe-menu-4').click();el('orbe-panel-4').scrollIntoView({block:'nearest'});};
function buttons(){el('llm-load').disabled=!!worker;el('llm-unload').disabled=!worker;el('llm-answer').disabled=!loaded||!!job;showEngine();}
function stop(message){request++;clearTimeout(timer);worker?.terminate();worker=null;job='';loaded=false;status(message);buttons();}
function timeout(ms){clearTimeout(timer);timer=setTimeout(()=>stop('Delai depasse. Worker arrete ; SNN conserve.'),ms);}
el('llm-load').onclick=()=>{
 if(worker)return;if(!window.isSecureContext||!navigator.gpu||!window.Worker){status('WebGPU/Worker absent : SNN seul.');return;}
 try{
  const w=new Worker('./llm-worker.js',{type:'module'});worker=w;job='load';const id=++request;window.GenesisReleaseGPU?.();
  w.onerror=()=>{if(worker===w)stop('Erreur du Worker ou du module distant. SNN conserve.');};
  w.onmessage=({data:m})=>{if(worker!==w||m.id!==request)return;
   if(m.kind==='progress'){status('Chargement : '+fixed(m.progress*100,0)+' % · '+String(m.text||''));return;}
   if(m.kind==='error'){stop('LLM indisponible : '+m.text);return;}
   if(m.kind==='loaded'){clearTimeout(timer);job='';loaded=true;status('Charge : '+m.model+' · WebLLM '+m.version);buttons();}
   if(m.kind==='chunk')el('llm-output').textContent=m.text;
   if(m.kind==='done'){clearTimeout(timer);job='';el('llm-output').textContent=m.text||'(sortie vide)';el('llm-metrics').textContent='Premier fragment texte '+fixed(m.firstTextMs,0)+' ms · total '+fixed(m.elapsedMs,0)+' ms · tokens generes '+(m.tokens??'non fournis')+' · decode moteur '+fixed(m.usage?.decode_tokens_per_s,1)+' tok/s';status('Generation terminee.');buttons();}
  };
  status('Initialisation locale. Les poids sont telecharges a la demande.');buttons();timeout(300000);w.postMessage({kind:'load',id});
 }catch(e){stop('Initialisation impossible : '+String(e?.message||e));}
};
el('llm-unload').onclick=()=>stop('LLM decharge. Le cache des poids peut rester dans le navigateur.');
el('llm-answer').onclick=()=>{
 if(!worker||!loaded||job)return;
 const observed=currentFaceMeasurement(),rates=observed?.faceRates??null;
 const top=rates?rates.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([i,v])=>'F'+i+'='+fixed(v*100,1)+'%').join(', '):'mesures indisponibles';
 const r=ctl.report();const prompt='Question: '+(questionField.value.trim()||'Explique les mesures du reseau.')+'\nContexte SNN: '+(gpuSession?gpuSession.graph.n:n)+' neurones; '+top+'; F10=C20; coactivite historique '+(observed?.coactivity!=null?fixed(observed.coactivity*100,1)+'%':'indisponible')+'; source '+(shape?'rejeu de question':'direct')+'; phase '+(ctl.enabled?r.phase:'controle inactif')+'.';
 job='generate';el('llm-output').textContent='';el('llm-metrics').textContent='';status('Generation locale en cours.');buttons();timeout(90000);worker.postMessage({kind:'generate',id:++request,prompt});
};
window.addEventListener('pagehide',()=>{if(worker)stop('Page suspendue ou fermee : Worker arrete.');});
setInterval(report,1000);report();buttons();
})();
