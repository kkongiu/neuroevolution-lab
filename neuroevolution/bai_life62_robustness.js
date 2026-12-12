"use strict";
// LIFE62: frozen LIFE61 robustness replication, protocol docs/BAI_LIFE62_PROTOCOL.md
const SEEDS=Array.from({length:32},(_,i)=>44900+i);
const ARMS=["static","fixed_decay","discounted_ucb","predictive_independent","reliability","hmm_reliability","sharpen_reliability","tri_fast","tri_adaptive","tri_fixed","tri_global","tri_no_context"];
const PROFILES={short:{h:480,len:[35,85],move:[.10,.10],hi:[.65,.85],lo:[.10,.30],err:[.10,.25]},long:{h:1440,len:[100,240],move:[.25,.25],hi:[.65,.85],lo:[.10,.30],err:[.10,.40]},weak:{h:960,len:[45,135],move:[.45,.45],hi:[.52,.68],lo:[.30,.45],err:[.15,.40]},harsh:{h:720,len:[30,150],move:[.10,.75],hi:[.55,.85],lo:[.15,.40],err:[.05,.65]}};
const SCENARIOS=["stable","recurring","unseen"].flatMap(p=>Object.keys(PROFILES).map(c=>p+"_"+c));
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
function world(seed,h=1440){
  const r=rng(seed*7919+191);
  const patches=[0,1,2,3];
  for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[patches[i],patches[j]]=[patches[j],patches[i]];}
  return {patches,start:Math.floor(r()*4),draws:Array.from({length:h},()=>({food:Array.from({length:4},()=>r()),explore:r(),pick:r(),tie:r(),sham:Math.floor(r()*4)}))};
}

const norm=v=>{const z=v.reduce((a,b)=>a+b,0);if(!(z>0))throw Error("normalization");return v.map(x=>x/z);};
const avg=v=>v.reduce((a,b)=>a+b,0)/v.length;
const dist=(a,b)=>Number((a&1)!==(b&1))+Number((a&2)!==(b&2));
function environment(seed,scenario,W){
  const [pattern,profile]=scenario.split("_"),P=PROFILES[profile],stable=pattern==="stable";
  const [A,B]=W.patches,wr=rng(seed*1237+667),cr=rng(seed*3253+197),sr=rng(seed*1717+311);
  const symbols=[0,1,2,3];for(let i=3;i>0;i--){const j=Math.floor(cr()*(i+1));[symbols[i],symbols[j]]=[symbols[j],symbols[i]];}
  const sample=range=>range[0]+sr()*(range[1]-range[0]);
  const best=[],lengths=[],starts=[],hi=[],lo=[],move=[],err=[],blind=[],phaseAt=[],cues=[];
  let t=0;
  while(t<P.h){
    const i=lengths.length,available=W.patches.filter(k=>k!==best[i-1]),n=Math.min(P.h-t,P.len[0]+Math.floor(sr()*(P.len[1]-P.len[0]+1)));
    starts.push(t);lengths.push(n);best.push(stable?A:pattern==="recurring"?[A,B][i%2]:available[Math.floor(wr()*available.length)]);
    const hp=sample(P.hi),lp=sample(P.lo);hi.push(stable&&i?hi[0]:hp);lo.push(stable&&i?lo[0]:lp);move.push(sample(P.move));err.push(sample(P.err));blind.push(profile==="harsh"&&sr()<.25);
    const q=symbols[stable?0:pattern==="recurring"?i%2:i%4];
    for(let j=0;j<n;j++){phaseAt.push(i);const a=cr(),b=cr();cues.push(blind[i]?-1:q^(a<err[i]?1:0)^(b<err[i]?2:0));}
    t+=n;
  }
  return {h:P.h,best,lengths,starts,hi,lo,move,phaseAt,cues};
}
function trial(seed,scenario,arm,W,E){
  const tri=arm.startsWith("tri_"), triGlobal=arm==="tri_global", triNo=arm==="tri_no_context", triLatent=tri&&!triGlobal&&!triNo;
  const hazard=arm==="reliability", sharpen=hazard||arm==="sharpen_reliability"||triLatent, latent=triLatent||["reliability","hmm_reliability","sharpen_reliability"].includes(arm), ctx=false,joint=latent;
  const dynamic=["reliability","hmm_reliability","sharpen_reliability"].includes(arm), mix=dynamic;
  const rExpert=Array(triNo?2:3).fill(0), wSum=[0,0,0];
  const weightsExpert=()=>{if(arm==="tri_fixed")return [1/3,1/3,1/3];const z=Math.max(...rExpert);return norm(rExpert.map(x=>Math.exp(3*(x-z))));};
  const medium=Array.from({length:4},()=>({n:0,s:0,t:0}));
  let reliability=0,mixSum=0,loss=0,ctxLoss=0,fastLoss=0;
  const weight=()=>dynamic?1/(1+Math.exp(-3*reliability)):arm==="frozen_mix"?.5:0;
  const ll=(p,y)=>Math.log(y?p:1-p);
  const pr=rng(seed*2137+983);
  const bank=Array.from({length:8},()=>Array.from({length:4},()=>({n:2,s:1+(pr()*2-1)*.1})));
  const raw=Array.from({length:4},()=>Array.from({length:4},()=>({n:0,s:0})));
  const mem=Array.from({length:4},()=>({n:0,s:0,t:0,nf:0,sf:0,g:0}));
  let belief=Array(8).fill(1/8),surprise=0,patch=W.start,history=[],food=0,cost=0,moves=0,optimal=0,earlyFood=0,earlyCost=0,ent=0,maxp=0,gate=0;
  const used=Array(8).fill(0),samples=Array(4).fill(0),firstVisit=E.lengths.slice();
  const phaseFood=E.lengths.map(()=>0),phaseCost=E.lengths.map(()=>0);let moveCost=0;
  function trace(k,t){const m=mem[k],f=2**(-(t-m.t)/20),nf=m.nf*f,sf=m.sf*f;return {nf,sf,fast:(sf+1)/(nf+2),slow:(m.s+1)/(m.n+2),w:1/(1+Math.exp(-(Math.log(.25)+4*m.g)))};}
  function pp(j,k){const m=bank[j][k];return (m.s+1)/(m.n+2);}
  for(let t=0;t<E.h;t++){
    const phase=E.phaseAt[t],offset=t-E.starts[phase],best=E.best[phase],cue=E.cues[t],d=W.draws[t];
    let obs=cue<0?0:cue;
    if(ctx&&arm==="temporal_context"){
      history.push(obs);if(history.length>5)history.shift();
      const counts=Array.from({length:4},(_,j)=>history.filter(x=>x===j).length),max=Math.max(...counts);
      obs=[...history].reverse().find(x=>counts[x]===max);
    }
    if(latent){
      const h=hazard?.02+.28*surprise:.02;
      belief=norm(belief.map((p,j)=>{const ds=cue<0?0:dist(j%4,cue);return ((1-h)*p+h/8)*(cue<0?1:.2**ds*.8**(2-ds));}));
      ent-=belief.reduce((s,p)=>s+p*Math.log(p),0);maxp+=Math.max(...belief);
      const win=belief.indexOf(Math.max(...belief));used[win]++;
    }
    const choices=[patch,(patch+3)%4,(patch+1)%4],c=k=>k===patch?1:1+E.move[phase];
    function contextual(k){return belief.reduce((a,p,j)=>a+p*pp(j,k),0);}
    function experts(k){const q=trace(k,t),m=medium[k],f=2**(-(t-m.t)/80), mid=(m.s*f+1)/(m.n*f+2);return triNo?[q.fast,q.slow]:[triGlobal?mid:contextual(k),q.fast,q.slow];}
    function prediction(k){
      if(tri){const w=weightsExpert();return experts(k).reduce((a,p,i)=>a+w[i]*p,0);}
      if(latent){const w=weight();return (1-w)*contextual(k)+w*trace(k,t).fast;}
      if(ctx){const m=raw[obs][k];return (m.s+1)/(m.n+2);}
      const m=mem[k],q=trace(k,t);
      if(arm==="predictive_independent")return (1-q.w)*q.slow+q.w*q.fast;
      if(arm==="fixed_decay"||arm==="discounted_ucb")return q.fast;
      return q.slow;
    }
    function score(k){const q=trace(k,t),m=mem[k];let bonus=.4/Math.sqrt(1+(arm==="static"?m.n:q.nf));if(tri&&arm!=="tri_fast"){const w=weightsExpert(),ws=w[w.length-1];bonus=(1-ws)*.4/Math.sqrt(1+q.nf)+ws*.4/Math.sqrt(1+m.n);}if(arm==="discounted_ucb")bonus=.25*Math.sqrt(2*Math.log(1+mem.reduce((a,_,j)=>a+trace(j,t).nf,0))/(q.nf+1));return (prediction(k)+bonus)/c(k);}
    const scores=choices.map(score),top=Math.max(...scores),ties=choices.filter((_,i)=>Math.abs(scores[i]-top)<1e-12);
    const dest=d.explore<.1?choices[Math.floor(d.pick*3)]:ties[Math.floor(d.tie*ties.length)];
    const p=prediction(dest),y=Number(d.food[dest]<(dest===best?E.hi[phase]:E.lo[phase])),q=trace(dest,t),m=mem[dest];
    loss-=ll(p,y);
    if(tri){const ex=experts(dest),w=weightsExpert();for(let j=0;j<w.length;j++){wSum[triNo?j+1:j]+=w[j];if(arm!=="tri_fixed")rExpert[j]=.95*rExpert[j]+ll(ex[j],y);}
      if(triGlobal){const mm=medium[dest],f=2**(-(t-mm.t)/80);medium[dest]={n:mm.n*f+1,s:mm.s*f+y,t};}
    }
    if(latent){
      const C=contextual(dest), F=q.fast,w=tri?weightsExpert()[1]:weight();
      mixSum+=tri?0:w;ctxLoss-=ll(C,y);fastLoss-=ll(F,y);
      if(dynamic)reliability=Math.max(-4,Math.min(4,.95*reliability+ll(F,y)-ll(C,y)));
      if(joint)belief=norm(belief.map((v,j)=>v*(y?pp(j,dest):1-pp(j,dest))));
      const weights=sharpen?norm(belief.map(v=>v*v)):belief;
      for(let j=0;j<8;j++){const b=bank[j][dest];b.n+=weights[j];b.s+=weights[j]*y;}
      if(hazard)surprise=.9*surprise+.1*Math.max(0,C-y-.1);
    }
    if(ctx){raw[obs][dest].n++;raw[obs][dest].s+=y;}
    const g=arm==="predictive_independent"?Math.max(-4,Math.min(4,.9*m.g+Math.log(y?q.fast:1-q.fast)-Math.log(y?q.slow:1-q.slow))):0;
    mem[dest]={n:m.n+1,s:m.s+y,t,nf:q.nf+1,sf:q.sf+y,g};if(arm==="predictive_independent")gate+=q.w;
    const cc=c(dest);food+=y;cost+=cc;moves+=Number(dest!==patch);moveCost+=dest!==patch?E.move[phase]:0;optimal+=Number(dest===best);samples[dest]++;phaseFood[phase]+=y;phaseCost[phase]+=cc;
    if(dest===best)firstVisit[phase]=Math.min(firstVisit[phase],offset);
    if(phase>0&&offset<30){earlyFood+=y;earlyCost+=cc;}patch=dest;
  }
  if(samples.reduce((a,b)=>a+b,0)!==E.h||Math.abs(cost-E.h-moveCost)>1e-8||food>E.h)throw Error("ledger");
  return {steps:E.h,seed,scenario,arm,food,cost,moves,optimal,earlyFood,earlyCost,firstVisit:firstVisit.slice(1),samples,phaseEff:phaseFood.map((x,i)=>x/phaseCost[i]),entropy:latent?ent/E.h:null,maxp:latent?maxp/E.h:null,used,gate:gate/E.h,mixWeight:tri?wSum[1]/E.h:mixSum/E.h,expertWeights:tri?wSum.map(x=>x/E.h):null,logLoss:loss/E.h,ctxLoss:latent?ctxLoss/E.h:null,fastLoss:latent?fastLoss/E.h:null};
}
function life62(lo=44900,hi=44932){const rows=[];for(const seed of SEEDS.filter(s=>s>=lo&&s<hi)){const W=world(seed);for(const sc of SCENARIOS){const E=environment(seed,sc,W);for(const arm of ARMS)rows.push(trial(seed,sc,arm,W,E));}}return rows;}
function aggregate62(rows){
  if(rows.length!==4608||new Set(rows.map(r=>r.seed+"/"+r.scenario+"/"+r.arm)).size!==4608)throw Error("coverage");
  const lookup=new Map(rows.map(r=>[r.seed+"/"+r.scenario+"/"+r.arm,r])),eff=r=>r.food/r.cost,early=r=>r.earlyFood/r.earlyCost;
  const stable=SCENARIOS.filter(s=>s.startsWith("stable_")),changing=SCENARIOS.filter(s=>!s.startsWith("stable_")),recurring=changing.filter(s=>s.startsWith("recurring")),unseen=changing.filter(s=>s.startsWith("unseen")),readable=recurring.filter(s=>s.endsWith("informative")||s.endsWith("noisy")),hard=changing.filter(s=>s.endsWith("ambiguous")||s.endsWith("blind"));
  const groups={stable,changing,recurring,unseen,...Object.fromEntries(Object.keys(PROFILES).map(x=>[x,changing.filter(s=>s.endsWith(x))]))};
  const means={};for(const sc of [...SCENARIOS,...Object.keys(groups)]){means[sc]={};for(const arm of ARMS){const rr=rows.filter(r=>r.arm===arm&&(groups[sc]?groups[sc].includes(r.scenario):r.scenario===sc));means[sc][arm]={eff:avg(rr.map(eff)),early:avg(rr.map(early)),firstVisit:avg(rr.map(r=>avg(r.firstVisit))),moves:avg(rr.map(r=>r.moves)),cost:avg(rr.map(r=>r.cost)),entropy:rr[0].entropy===null?null:avg(rr.map(r=>r.entropy)),maxp:rr[0].maxp===null?null:avg(rr.map(r=>r.maxp)),slots:avg(rr.map(r=>r.used.filter(x=>x>0).length)),mixWeight:avg(rr.map(r=>r.mixWeight)),expertWeights:rr[0].expertWeights===null?null:[0,1,2].map(j=>avg(rr.map(r=>r.expertWeights[j]))),logLoss:avg(rr.map(r=>r.logLoss)),ctxLoss:rr[0].ctxLoss===null?null:avg(rr.map(r=>r.ctxLoss)),fastLoss:rr[0].fastLoss===null?null:avg(rr.map(r=>r.fastLoss))};}}
  function contrast(sc,b,metric=eff,a="tri_adaptive"){const ds=SEEDS.map(seed=>avg(sc.map(s=>metric(lookup.get(seed+"/"+s+"/"+a))-metric(lookup.get(seed+"/"+s+"/"+b)))));const m=avg(ds),se=Math.sqrt(ds.reduce((z,d)=>z+(d-m)**2,0)/31/32);return {mean:m,ci:[m-2.040*se,m+2.040*se],differences:ds};}
  const specs=[["stable/static",stable,"static",-.025,eff],["changing/fixed_decay",changing,"fixed_decay",0,eff],["changing/discounted_ucb",changing,"discounted_ucb",0,eff],["changing/reliability",changing,"reliability",-.025,eff],["early/reliability",changing,"reliability",-.025,early],["unseen/fixed_decay",unseen,"fixed_decay",-.025,eff],["recurring/tri_no_context",recurring,"tri_no_context",0,eff],["changing/tri_fixed",changing,"tri_fixed",0,eff]];
  const contrasts=Object.fromEntries(specs.map(([k,sc,b,margin,metric])=>[k,{...contrast(sc,b,metric),margin}]));
  const gates=Object.fromEntries(Object.entries(contrasts).map(([k,v])=>[k,v.ci[0]>v.margin]));
  const secondary={};for(const [g,sc] of Object.entries(groups))for(const b of ARMS.filter(a=>a!=="tri_adaptive"))secondary[g+"/"+b]={total:contrast(sc,b),early:contrast(sc,b,early)};
  return {means,contrasts,secondary,gates,promote:Object.values(gates).every(Boolean),trials:rows.length,decisions:rows.reduce((z,r)=>z+r.steps,0),scope:"frozen LIFE61 policies, varied horizons and phase parameters, four patches, no F65"};
}
if(typeof require!=="undefined"&&require.main===module){const rows=life62();console.log(JSON.stringify({rows,...aggregate62(rows)}));}
