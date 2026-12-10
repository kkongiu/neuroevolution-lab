function life19(){
 const arms=["single_fast","neutral_periodic","neutral_info","neutral_voi","neutral_voi_reserve","neutral_voi_sham"],families=["linear","interaction"],seqs={stable:[0,0,0,0,0,0],recurring:[0,1,0,2,1,0],novel:[0,1,2,3,4,5],mixed:[0,1,0,2,3,1]},rows=[];
 const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
 const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]);
 const f=vectors.map(v=>{const x=[...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))];return x.map(z=>z/Math.sqrt(x.length))});
 const D=f[0].length,clip=x=>Math.max(0,Math.min(1,x)),ipairs=[[1,2],[3,4],[1,3],[2,4],[1,4],[2,3]],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const entropy=p=>p<=0||p>=1?0:-p*Math.log(p)-(1-p)*Math.log(1-p);
 const H=p=>-p.reduce((s,v)=>s+(v>0?v*Math.log(v):0),0);
 const pred=(w,id)=>clip(.5+w.reduce((s,v,j)=>s+v*f[id][j],0));
 const dist=(a,b)=>Math.sqrt(a.reduce((s,v,j)=>s+(v-b[j])**2,0));
 function update(w,id,r,p){for(let j=0;j<D;j++)w[j]+=.8*(r-p)*f[id][j]}
 function model(w,loss=0){return {w,loss,ring:new Float64Array(40),count:0,sum:0}}
 function record(m,e){const j=m.count%40;m.sum+=e-m.ring[j];m.ring[j]=e;m.count++;m.loss=.95*m.loss+e}
 for(let seed=8700;seed<8724;seed++)for(let fi=0;fi<2;fi++){
  const family=families[fi],order=[0,1,2,3,4,5],shuffle=rnd(seed*3299+fi*1951+43);
  for(let i=5;i>0;i--){let j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  for(const [si,[sequence,rules]] of Object.entries(seqs).entries())for(const noise of ["standard","noisy"]){
   const env=rnd(seed*17311+fi*7919+si*613+71),drng=rnd(seed*11321+fi*733+si*223+37),bounds=[0];
   for(let j=0;j<5;j++)bounds.push(bounds[j]+100+Math.floor(drng()*131));bounds.push(1200);
   if(bounds.slice(1).some((b,j)=>b-bounds[j]<50))throw Error("short block");
   const high=noise==="standard"?.8:.65,prob=(rule,id)=>{let k=order[rule];return (fi===0?vectors[id][k+1]:vectors[id][ipairs[k][0]]*vectors[id][ipairs[k][1]])>0?high:1-high};
   const prng=rnd(seed*21317+fi*181+si*733+119);
   const episodes=Array.from({length:1200},(_,t)=>{
    const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0,block=bounds.findIndex((v,i)=>i>0&&t<v)-1,rule=rules[block],p=[prob(rule,a),prob(rule,b)];return{ids:[a,b],p,r:p.map(q=>Number(env()<q)),block,rule,future:Array.from({length:8},()=>{const x=Math.floor(prng()*128),y=Math.floor(prng()*127);return[x,y>=x?y+1:y]})}
   });
   for(const arm of arms){
    const rng=rnd(seed*49999+fi*1237+si*829+29),evrng=rnd(seed*6197+fi*331+si*31+17),current=model(new Float64Array(D)),bank=[],neutral=arm.startsWith("neutral"),event=arm.endsWith("_event"),single=arm==="single_fast";
    let posterior=[1],expected=[],actual=[],oracle=[],mass=0,eligible=0,admitted=0,evicted=0,duplicates=0,qualityReject=0,reservoirReject=0,peakSlots=0,diagnostics=[],opportunities=0,probes=0,deviations=0,probeCost=0,infoGain=0,observedEntropyChange=0,probeEntropyChange=0,probePredictedGain=0,probeChosenTrueReward=0,reserve=6,reserveSum=0,lowReserve=0,shortage=0,spill=0,voiSum=0,voiCount=0,voiChanges=0,voiLowChanges=0,voiLowDecisions=0,voiHighChanges=0,voiHighDecisions=0;
    for(let t=0;t<1200;t++){
     const ep=episodes[t],models=[current,...bank],K=models.length;let mix;
     if(neutral)mix=posterior.map(p=>.98*p+.02/K);
     else{const min=Math.min(...models.map(m=>m.loss)),u=models.map(m=>Math.exp(min-m.loss)),sum=u.reduce((s,v)=>s+v,0);mix=u.map(v=>v/sum)}
     if([0,10,25,50].includes(t-bounds[ep.block])){
      const mse=m=>vectors.reduce((s,_,id)=>s+(pred(m.w,id)-prob(ep.rule,id))**2,0)/128,errors=bank.map(mse);
      diagnostics.push({block:ep.block,offset:t-bounds[ep.block],mapArchiveMSE:errors.length?errors[mix.slice(1).indexOf(Math.max(...mix.slice(1)))]:null,returning:rules.slice(0,ep.block).includes(ep.rule),slots:bank.length,currentMSE:mse(current),bestArchiveMSE:errors.length?Math.min(...errors):null,archiveMass:1-mix[0]});
     }
     const pp=ep.ids.map(id=>models.map(m=>pred(m.w,id))),p=pp.map(v=>v.reduce((s,x,j)=>s+x*mix[j],0));
     const explore=rng(),tie=rng(),probeDraw=rng(),probeTie=rng();
     const greedy=Math.abs(p[0]-p[1])<1e-12?Number(tie>=.5):Number(p[1]>p[0]);
     let a=explore<.1?Number(tie>=.5):greedy;
     const priorEntropy=H(mix),U=K>1?priorEntropy/Math.log(K):0;
     const q=pp.map(v=>v.map((x,j)=>j===0?.5:Math.max(.05,Math.min(.95,x))));
     const predictive=q.map(v=>v.reduce((s,x,j)=>s+x*mix[j],0));
     const information=q.map((v,k)=>Math.max(0,entropy(predictive[k])-v.reduce((s,x,j)=>s+mix[j]*entropy(x),0)));
     let probing=false;
     reserveSum+=reserve;lowReserve+=Number(reserve<2);
     if(neutral&&explore>=.1&&U>=.5&&probeDraw<.2*U){
      opportunities++;
      if(arm==="neutral_info"){
       probing=true;probes++;
       a=Math.abs(information[0]-information[1])<1e-12?greedy:Number(information[1]>information[0]);
       deviations+=Number(a!==greedy);probeCost+=ep.p[greedy]-ep.p[a];probePredictedGain+=information[a]-information[greedy];probeChosenTrueReward+=ep.p[a];
      }
     }
     if(arm.startsWith("neutral_voi")&&explore>=.1&&K>1){
      // For a future pair with difference d_j, E[max] gain equals
      // (|sum prior*q*d|+|sum prior*(1-q)*d|-|sum prior*d|)/2.
      // This is exact for the one-observation fixed-model approximation.
      const values=[0,0];
      for(const [x,y] of ep.future){
       const d=models.map((m,j)=>mix[j]*(pred(m.w,x)-pred(m.w,y)));
       let total=0,s0=0,s1=0;
       for(let j=0;j<K;j++){total+=d[j];s0+=d[j]*q[0][j];s1+=d[j]*q[1][j]}
       values[0]+=.5*(Math.abs(s0)+Math.abs(total-s0)-Math.abs(total));
       values[1]+=.5*(Math.abs(s1)+Math.abs(total-s1)-Math.abs(total));
      }
      values[0]=Math.max(0,values[0]/8);values[1]=Math.max(0,values[1]/8);
      const h=arm==="neutral_voi"?8:8*clip(reserve/8),score=p.map((v,j)=>v+h*values[arm==="neutral_voi_sham"?1-j:j]);
      a=Math.abs(score[0]-score[1])<1e-12?greedy:Number(score[1]>score[0]);
      voiCount++;voiSum+=values[a];voiChanges+=Number(a!==greedy);
      if(reserve<2){voiLowDecisions++;voiLowChanges+=Number(a!==greedy)}else{voiHighDecisions++;voiHighChanges+=Number(a!==greedy)}
      if(a!==greedy){probing=true;probes++;deviations++;probeCost+=ep.p[greedy]-ep.p[a];probePredictedGain+=information[a]-information[greedy];probeChosenTrueReward+=ep.p[a]}
     }
     const id=ep.ids[a],r=ep.r[a];infoGain+=information[a];
     expected.push(ep.p[a]);actual.push(r);oracle.push(Math.max(...ep.p));mass+=1-mix[0];
     const next=reserve+r-.55;shortage+=Math.max(0,-next);spill+=Math.max(0,next-12);reserve=Math.min(12,Math.max(0,next));
     if(neutral){const u=mix.map((q,j)=>{const v=j===0?.5:Math.max(.05,Math.min(.95,pp[a][j]));return q*(r?v:1-v)}),sum=u.reduce((s,v)=>s+v,0);posterior=u.map(v=>v/sum);const delta=priorEntropy-H(posterior);observedEntropyChange+=delta;if(probing)probeEntropyChange+=delta}
     for(let j=0;j<K;j++)record(models[j],(r-pp[a][j])**2);
     update(current.w,id,r,pp[a][0]);
     if(single||(t+1)%(event?20:47)!==0||(event&&t+1<40))continue;
     if(event){const mature=bank.filter(m=>m.count>=40),best=mature.length?Math.min(...mature.map(m=>m.sum/40)):Infinity;
      if(current.sum/40>=.23||(bank.length&&!mature.length)||current.sum/40>best-.01){qualityReject++;continue}}
     if(bank.some(m=>dist(m.w,current.w)<=.25)){duplicates++;continue}
     eligible++;
     if(bank.length===3&&evrng()>=3/eligible){reservoirReject++;continue}
     if(bank.length===3){const j=Math.floor(evrng()*bank.length);bank.splice(j,1);if(neutral)posterior.splice(j+1,1);evicted++}
     bank.push(model(current.w.slice(),current.loss));admitted++;peakSlots=Math.max(peakSlots,bank.length);
     if(neutral){const total=posterior.reduce((s,v)=>s+v,0);posterior=posterior.map(v=>.9*v/total);posterior.push(.1);if(Math.abs(posterior.reduce((s,v)=>s+v,0)-1)>1e-9)throw Error("posterior")}
    }
    const mean=(x,a,b)=>x.slice(a,b).reduce((s,v)=>s+v,0)/(b-a),early=bounds.slice(0,6).map(t=>mean(expected,t,t+50)),late=bounds.slice(1).map(t=>mean(expected,t-50,t));
    if(Math.abs(reserve-(6+actual.reduce((s,v)=>s+v,0)-.55*1200+shortage-spill))>1e-8)throw Error("resource ledger");
    if(peakSlots>3||diagnostics.length!==bounds.slice(0,6).reduce((s,v,j)=>s+[0,10,25,50].filter(k=>v+k<bounds[j+1]).length,0)||admitted-evicted!==bank.length)throw Error("archive invariant");
    rows.push({seed,family,sequence,noise,arm,bounds,expected:mean(expected,0,1200),actual:mean(actual,0,1200),oracle:mean(oracle,0,1200),returnEarly:(early[2]+early[4]+early[5])/3,early,late,archiveMass:mass/1200,eligible,admitted,evicted,duplicates,qualityReject,reservoirReject,peakSlots,finalSlots:bank.length,probeRate:probes/1200,opportunityRate:opportunities/1200,deviationRate:deviations/1200,probeCost:probes?probeCost/probes:0,probePredictedGain:probes?probePredictedGain/probes:0,probeChosenTrueReward:probes?probeChosenTrueReward/probes:0,infoGain:infoGain/1200,observedEntropyChange:observedEntropyChange/1200,probeEntropyChange:probes?probeEntropyChange/probes:0,meanReserve:reserveSum/1200,lowReserveFraction:lowReserve/1200,shortagePerDecision:shortage/1200,spill,finalReserve:reserve,meanVOI:voiCount?voiSum/voiCount:0,voiDeviationRate:voiChanges/1200,voiLowDeviation:voiLowDecisions?voiLowChanges/voiLowDecisions:null,voiHighDeviation:voiHighDecisions?voiHighChanges/voiHighDecisions:null,diagnostics});
   }
  }
 }
 const summary=[];
 for(const sequence of Object.keys(seqs))for(const noise of ["all","standard","noisy"]){
  const q=rows.filter(r=>r.sequence===sequence&&(noise==="all"||r.noise===noise));
  const means=Object.fromEntries(arms.map(arm=>{const rr=q.filter(r=>r.arm===arm),d=rr.flatMap(r=>r.diagnostics.filter(x=>x.returning&&x.offset===0)),withArchive=d.filter(x=>x.bestArchiveMSE!==null);return[arm,{...Object.fromEntries(["expected","actual","oracle","returnEarly","archiveMass","eligible","admitted","evicted","qualityReject","peakSlots","finalSlots","probeRate","opportunityRate","deviationRate","probeCost","probePredictedGain","probeChosenTrueReward","infoGain","observedEntropyChange","probeEntropyChange","meanReserve","lowReserveFraction","shortagePerDecision","finalReserve","meanVOI","voiDeviationRate"].map(k=>[k,avg(rr,k)])),returnArchiveAvailable:d.length?withArchive.length/d.length:null,returnArchiveBetter:withArchive.length?withArchive.filter(x=>x.bestArchiveMSE<x.currentMSE).length/withArchive.length:null,returnArchiveMSE:withArchive.length?avg(withArchive,"bestArchiveMSE"):null,returnCurrentMSE:withArchive.length?avg(withArchive,"currentMSE"):null}]}));
  summary.push({sequence,noise,means})
 }
 const contrasts={};for(const [sequence,key,a,b] of [
 ["mixed","expected","neutral_voi_reserve","neutral_periodic"],
 ["mixed","shortagePerDecision","neutral_voi","neutral_voi_reserve"],
 ["mixed","expected","neutral_voi_reserve","neutral_voi_sham"],
 ["stable","expected","neutral_voi_reserve","neutral_periodic"],
 ["novel","expected","neutral_voi_reserve","single_fast"],
 ...["neutral_periodic","neutral_info","neutral_voi","neutral_voi_sham","single_fast"].map(b=>["recurring","returnEarly","neutral_voi_reserve",b]),
 ...["neutral_info","neutral_voi","single_fast"].map(b=>["mixed","expected","neutral_voi_reserve",b]),
 ["mixed","shortagePerDecision","neutral_periodic","neutral_voi_reserve"],
 ["mixed","lowReserveFraction","neutral_voi","neutral_voi_reserve"]
 ]){
  const ds=[];for(let seed=8700;seed<8724;seed++){const q=rows.filter(r=>r.seed===seed&&r.sequence===sequence);ds.push(avg(q.filter(r=>r.arm===a),key)-avg(q.filter(r=>r.arm===b),key))}
  const m=ds.reduce((s,v)=>s+v,0)/24,se=Math.sqrt(ds.reduce((s,v)=>s+(v-m)**2,0)/23/24);contrasts[[sequence,key,a,b].join("/") ]={mean:m,ci:[m-2.069*se,m+2.069*se],differences:ds}
 }
 const recallAudit={};
 for(const sequence of ["recurring","mixed"])for(const arm of arms){
  recallAudit[sequence+"/"+arm]=[0,10,25,50].map(offset=>{
   const d=rows.filter(r=>r.sequence===sequence&&r.arm===arm).flatMap(r=>r.diagnostics.filter(x=>x.returning&&x.offset===offset&&x.bestArchiveMSE!==null));
   return {offset,n:d.length,bestMSE:d.length?avg(d,"bestArchiveMSE"):null,mapMSE:d.length?avg(d,"mapArchiveMSE"):null,gap:d.length?d.reduce((s,x)=>s+x.mapArchiveMSE-x.bestArchiveMSE,0)/d.length:null}
  })
 }
 return{rows,summary,contrasts,recallAudit}
}
console.log(JSON.stringify(life19(),null,2));
