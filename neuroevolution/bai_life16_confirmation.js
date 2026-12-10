function life16(){
 const arms=["single_fast","loss_mixture","hmm_current","hmm_fast","neutral_hmm","doubt_gate"],families=["linear","interaction"],seqs={familiar:[0,1,0,2,1,0],novel:[3,4,5,3,4,5],mixed:[0,3,1,4,0,5]},starts=[0,170,400,530,790,980,1200],rows=[],train=[];
 const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
 const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]);
 const f=vectors.map(v=>{const x=[...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))];return x.map(z=>z/Math.sqrt(x.length))});
 const D=f[0].length,clip=x=>Math.max(0,Math.min(1,x)),ipairs=[[1,2],[3,4],[1,3],[2,4],[1,4],[2,3]],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const pred=(w,id)=>clip(.5+w.reduce((s,v,j)=>s+v*f[id][j],0));
 function update(w,id,r,rate){const e=r-pred(w,id);for(let j=0;j<D;j++)w[j]+=rate*e*f[id][j]}
 const argmax=a=>a.indexOf(Math.max(...a));
 for(let seed=8400;seed<8432;seed++)for(let fi=0;fi<2;fi++){
  const family=families[fi],order=[0,1,2,3,4,5],shuffle=rnd(seed*3299+fi*1951+43),trng=rnd(seed*31013+fi*197+19);
  for(let i=5;i>0;i--){let j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  const prob=(rule,id)=>{let k=order[rule];return (fi===0?vectors[id][k+1]:vectors[id][ipairs[k][0]]*vectors[id][ipairs[k][1]])>0?.8:.2};
  const archive=Array.from({length:3},(_,k)=>{let w=new Float64Array(D);for(let i=0;i<600;i++){let id=Math.floor(trng()*128);update(w,id,Number(trng()<prob(k,id)),.2)}return w});
  train.push({seed,family,order,archiveMSE:archive.map((w,k)=>vectors.reduce((s,_,id)=>s+(pred(w,id)-prob(k,id))**2,0)/128)});
  for(const [si,seq] of Object.entries(seqs).entries())for(const noise of ["standard","noisy"])for(const duration of ["fixed","random"]){
   const [name,rules]=seq,env=rnd(seed*17311+fi*7919+si*613+71),drng=rnd(seed*11321+fi*733+si*223+37),bounds=duration==="fixed"?starts:[0];
   if(duration==="random"){for(let j=0;j<5;j++)bounds.push(bounds[j]+100+Math.floor(drng()*131));bounds.push(1200)}
   if(bounds.slice(1).some((b,j)=>b-bounds[j]<50))throw Error("short block");
   const testProb=(rule,id)=>noise==="standard"?prob(rule,id):prob(rule,id)>.5?.65:.35;
   const episodes=Array.from({length:1200},(_,t)=>{
    const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0,block=bounds.findIndex((v,i)=>i>0&&t<v)-1,rule=rules[block],p=[testProb(rule,a),testProb(rule,b)];return{ids:[a,b],p,r:p.map(q=>Number(env()<q)),block,rule}
   });
   for(const arm of arms){
    const rng=rnd(seed*49999+fi*1237+si*829+29),current=new Float64Array(D),models=arm==="single_fast"?[current]:[...archive,current],K=models.length;
    let posterior=Array(K).fill(1/K),loss=Array(K).fill(0),evidence=[0,0,0],expected=[],actual=[],oracle=[],mass=0,tp=0,tn=0,pos=0,neg=0,knownCorrect=0,knownConditional=0,firstKnown=0,knownN=0,phaseMass=Array(6).fill(0),phaseN=Array(6).fill(0);
    for(const ep of episodes){
     let mix;
     if(arm.startsWith("hmm_")||arm==="neutral_hmm"){const hazard=arm==="hmm_fast"?.10:.02;mix=posterior.map(p=>(1-hazard)*p+hazard/K)}
     else if(arm==="doubt_gate"){
      const max=Math.max(...evidence);
      if(max<1.5)mix=[0,0,0,1];
      else{const u=evidence.map(e=>Math.exp(e-max)),sum=u.reduce((s,v)=>s+v,0);mix=[...u.map(v=>v/sum),0]}
     }
     else if(arm==="loss_mixture"){const min=Math.min(...loss),u=loss.map(l=>Math.exp(min-l)),sum=u.reduce((s,v)=>s+v,0);mix=u.map(v=>v/sum)}
     else mix=Array(K).fill(1/K);
     const pp=ep.ids.map(id=>models.map(w=>pred(w,id))),p=pp.map(v=>v.reduce((s,x,j)=>s+x*mix[j],0));
     const explore=rng(),tie=rng(),a=explore<.1||Math.abs(p[0]-p[1])<1e-12?Number(tie>=.5):Number(p[1]>p[0]),id=ep.ids[a],r=ep.r[a];
     expected.push(ep.p[a]);actual.push(r);oracle.push(Math.max(...ep.p));
     const novelMass=K===4?mix[3]:arm==="single_fast"?1:0;mass+=novelMass;phaseMass[ep.block]+=novelMass;phaseN[ep.block]++;
     if(ep.rule>=3){pos++;tp+=Number(novelMass>.5)}else{neg++;tn+=Number(novelMass<=.5);if(arm!=="single_fast"){knownN++;knownCorrect+=Number(argmax(mix)===ep.rule);knownConditional+=Number(argmax(mix.slice(0,3))===ep.rule)}}
     if(arm.startsWith("hmm_")||arm==="neutral_hmm"){const u=mix.map((q,j)=>{const v=arm==="neutral_hmm"&&j===3?.5:Math.max(.05,Math.min(.95,pp[a][j]));return q*(r?v:1-v)}),sum=u.reduce((s,v)=>s+v,0);posterior=u.map(v=>v/sum);if(Math.abs(posterior.reduce((s,v)=>s+v,0)-1)>1e-9)throw Error("posterior")}
     if(arm==="doubt_gate")evidence=evidence.map((e,j)=>{const v=Math.max(.05,Math.min(.95,pp[a][j]));return .95*e+Math.log(2*(r?v:1-v))});
     if(arm==="loss_mixture")loss=loss.map((l,j)=>.95*l+(r-pp[a][j])**2);
     update(current,id,r,.8);
    }
    const mean=(x,a,b)=>x.slice(a,b).reduce((s,v)=>s+v,0)/(b-a),early=bounds.slice(0,6).map(t=>mean(expected,t,t+50)),late=bounds.slice(1).map(t=>mean(expected,t-50,t));
    rows.push({seed,family,sequence:name,noise,duration,bounds,arm,expected:mean(expected,0,1200),actual:mean(actual,0,1200),oracle:mean(oracle,0,1200),returnEarly:early.slice(2).reduce((s,v)=>s+v,0)/4,novelEarly:(early[1]+early[3]+early[5])/3,early,late,novelMass:mass/1200,phaseMass:phaseMass.map((v,k)=>v/phaseN[k]),sensitivity:pos?tp/pos:null,specificity:neg?tn/neg:null,balanced:pos&&neg?(tp/pos+tn/neg)/2:null,knownMAP:knownN?knownCorrect/knownN:null,knownConditionalMAP:knownN?knownConditional/knownN:null});
   }
  }
 }
 const summary=Object.keys(seqs).map(sequence=>({sequence,arms:Object.fromEntries(arms.map(arm=>{const q=rows.filter(r=>r.sequence===sequence&&r.arm===arm),keys=["expected","actual","oracle","returnEarly","novelEarly","novelMass","sensitivity","specificity","balanced","knownMAP","knownConditionalMAP"];return[arm,Object.fromEntries(keys.map(k=>[k,q[0][k]===null?null:avg(q,k)]))]}))}));
 const contrasts={};for(const [sequence,key,a,b] of [
 ...["doubt_gate","neutral_hmm","hmm_fast"].flatMap(arm=>[
 ["mixed","novelEarly",arm,"hmm_current"],["mixed","novelEarly",arm,"single_fast"],
 ["familiar","returnEarly",arm,"loss_mixture"],["mixed","expected",arm,"loss_mixture"],
 ["novel","expected",arm,"single_fast"],["mixed","balanced",arm,"hmm_current"]])
 ]){
  const ds=[];for(let seed=8400;seed<8432;seed++){const q=rows.filter(r=>r.seed===seed&&r.sequence===sequence);ds.push(avg(q.filter(r=>r.arm===a),key)-avg(q.filter(r=>r.arm===b),key))}
  const m=ds.reduce((s,v)=>s+v,0)/32,se=Math.sqrt(ds.reduce((s,v)=>s+(v-m)**2,0)/31/32);contrasts[[sequence,key,a,b].join("/") ]={mean:m,ci:[m-2.040*se,m+2.040*se],differences:ds}
 }
 const strata=[];
 for(const noise of ["standard","noisy"])for(const duration of ["fixed","random"])for(const sequence of Object.keys(seqs)){
 const q=rows.filter(r=>r.noise===noise&&r.duration===duration&&r.sequence===sequence);
 const means=Object.fromEntries(arms.map(arm=>{const rr=q.filter(r=>r.arm===arm);return[arm,Object.fromEntries(["expected","actual","oracle","returnEarly","novelEarly","balanced","sensitivity","specificity","knownMAP"].map(k=>[k,rr[0][k]===null?null:avg(rr,k)]))]}));
 const comparisons={};for(const [key,a,b] of [["expected","neutral_hmm","loss_mixture"],["novelEarly","neutral_hmm","single_fast"],["returnEarly","neutral_hmm","loss_mixture"],["balanced","neutral_hmm","hmm_current"]]){
 if(means[a][key]===null)continue;const ds=[];for(let seed=8400;seed<8432;seed++){const s=q.filter(r=>r.seed===seed);ds.push(avg(s.filter(r=>r.arm===a),key)-avg(s.filter(r=>r.arm===b),key))}
 const m=ds.reduce((s,v)=>s+v,0)/32,se=Math.sqrt(ds.reduce((s,v)=>s+(v-m)**2,0)/31/32);comparisons[[key,a,b].join("/") ]={mean:m,ci:[m-2.040*se,m+2.040*se]};
 }strata.push({noise,duration,sequence,means,comparisons})
 }
 return{rows,train,summary,contrasts,strata}
}
console.log(JSON.stringify(life16(),null,2));
