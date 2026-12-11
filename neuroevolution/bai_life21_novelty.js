function life21(){
 const arms=["single_fast","raw_neutral","life20","symmetric_soft","symmetric_gate","brier_soft","fixed_half"],families=["linear","interaction"],seqs={stable:[0,0,0,0,0,0],recurring:[0,1,0,2,1,0],novel:[0,1,2,3,4,5],mixed:[0,1,0,2,3,1]},rows=[];
 const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
 const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]);
 const f=vectors.map(v=>{const x=[...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))];return x.map(z=>z/Math.sqrt(x.length))});
 const D=f[0].length,clip=x=>Math.max(0,Math.min(1,x)),ipairs=[[1,2],[3,4],[1,3],[2,4],[1,4],[2,3]],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const pred=(w,id)=>{let x=.5;for(let j=0;j<D;j++)x+=w[j]*f[id][j];return clip(x)};
 const dist=(a,b)=>Math.sqrt(a.reduce((s,v,j)=>s+(v-b[j])**2,0));
 for(let seed=8900;seed<8932;seed++)for(let fi=0;fi<2;fi++){
  const family=families[fi],order=[0,1,2,3,4,5],shuffle=rnd(seed*3299+fi*1951+43);
  for(let i=5;i>0;i--){let j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  for(const [si,[sequence,rules]] of Object.entries(seqs).entries())for(const noise of ["standard","noisy"]){
   const env=rnd(seed*17311+fi*7919+si*613+71),drng=rnd(seed*11321+fi*733+si*223+37),bounds=[0];
   for(let j=0;j<5;j++)bounds.push(bounds[j]+100+Math.floor(drng()*131));bounds.push(1200);
   if(bounds.slice(1).some((b,j)=>b-bounds[j]<50))throw Error("short block");
   const high=noise==="standard"?.8:.65,prob=(rule,id)=>{let k=order[rule];return (fi===0?vectors[id][k+1]:vectors[id][ipairs[k][0]]*vectors[id][ipairs[k][1]])>0?high:1-high};
   const episodes=Array.from({length:1200},(_,t)=>{
    const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0,block=bounds.findIndex((v,i)=>i>0&&t<v)-1,rule=rules[block],p=[prob(rule,a),prob(rule,b)];return{ids:[a,b],p,r:p.map(q=>Number(env()<q)),block,rule}
   });
   for(const arm of arms){
    const rng=rnd(seed*49999+fi*1237+si*829+29),evrng=rnd(seed*6197+fi*331+si*31+17),w=new Float64Array(D),ema=new Float64Array(D),bank=[],smooth=!["single_fast","raw_neutral"].includes(arm),single=arm==="single_fast";
    let posterior=[1],expected=0,actual=0,early=0,earlyN=0,eligible=0,admitted=0,evicted=0,duplicates=0,diagnostics=[],mass=0,low=0,returnMass=0,returnLow=0;
    for(let t=0;t<1200;t++){
     const ep=episodes[t],models=[w,...bank],K=models.length,mix=posterior.map(p=>.98*p+.02/K),offset=t-bounds[ep.block],returning=rules.slice(0,ep.block).includes(ep.rule),A=1-mix[0];
     let decision=mix;
     if(K>1&&(arm==="symmetric_gate"||arm==="fixed_half")){
      const a=arm==="symmetric_gate"?Math.max(0,2*A-1):.5;
      decision=[1-a,...mix.slice(1).map(p=>a*p/A)];
     }
     if(Math.abs(decision.reduce((s,x)=>s+x,0)-1)>1e-9)throw Error("decision sum");
     const dm=1-decision[0];mass+=dm;low+=Number(dm<.1);
     if(returning&&[0,10,25,50].includes(offset)){
      const mse=m=>vectors.reduce((s,_,id)=>s+(pred(m,id)-prob(ep.rule,id))**2,0)/128,errors=bank.map(mse);
      diagnostics.push([ep.block,offset,mse(w),errors.length?Math.min(...errors):null,errors.length?errors[mix.slice(1).indexOf(Math.max(...mix.slice(1)))]:null])
     }
     const pp=ep.ids.map(id=>models.map(m=>pred(m,id))),p=pp.map(v=>v.reduce((s,x,j)=>s+x*decision[j],0));
     const explore=rng(),tie=rng();rng();rng();
     const greedy=Math.abs(p[0]-p[1])<1e-12?Number(tie>=.5):Number(p[1]>p[0]),a=explore<.1?Number(tie>=.5):greedy,id=ep.ids[a],r=ep.r[a];
     expected+=ep.p[a];actual+=r;if(returning&&offset<50){early+=ep.p[a];earlyN++;returnMass+=dm;returnLow+=Number(dm<.1)}
     const u=mix.map((q,j)=>{
      const x=pp[a][j];
      if(arm==="brier_soft")return q*Math.exp(-2*(r-x)**2);
      const v=j===0&&arm==="raw_neutral"?.5:j===0&&["life20","fixed_half"].includes(arm)?.5+.5*(x-.5):Math.max(.05,Math.min(.95,x));
      return q*(r?v:1-v);
     }),sum=u.reduce((s,v)=>s+v,0);posterior=u.map(v=>v/sum);
     for(let j=0;j<D;j++){w[j]+=.8*(r-pp[a][0])*f[id][j];if(smooth)ema[j]+=.05*(w[j]-ema[j])}
     if(single||(t+1)%47!==0)continue;
     const candidate=smooth?ema:w;
     if(bank.some(m=>dist(m,candidate)<=.25)){duplicates++;continue}
     eligible++;if(bank.length===3&&evrng()>=3/eligible)continue;
     if(bank.length===3){const j=Math.floor(evrng()*bank.length);bank.splice(j,1);posterior.splice(j+1,1);evicted++}
     bank.push(candidate.slice());admitted++;
     const total=posterior.reduce((s,v)=>s+v,0);posterior=posterior.map(v=>.9*v/total);posterior.push(.1);
     if(Math.abs(posterior.reduce((s,v)=>s+v,0)-1)>1e-9)throw Error("posterior");
    }
    if(admitted-evicted!==bank.length||bank.length>3)throw Error("archive invariant");
    rows.push({seed,family,sequence,noise,arm,expected:expected/1200,actual:actual/1200,returnEarly:earlyN?early/earlyN:null,mass:mass/1200,low:low/1200,returnMass:earlyN?returnMass/earlyN:null,returnLow:earlyN?returnLow/earlyN:null,eligible,admitted,evicted,duplicates,diagnostics})
   }
  }
 }
 if(rows.length!==3584)throw Error("row count");
 const summary={};for(const sequence of Object.keys(seqs))for(const arm of arms){const q=rows.filter(r=>r.sequence===sequence&&r.arm===arm);summary[sequence+"/"+arm]={...Object.fromEntries(["expected","actual","returnEarly","mass","low","returnMass","returnLow","admitted"].map(k=>[k,q[0][k]===null?null:avg(q,k)])),diagnostics:[0,10,25,50].map(offset=>{const d=q.flatMap(r=>r.diagnostics.filter(x=>x[1]===offset&&x[3]!==null));return{offset,n:d.length,current:d.length?d.reduce((s,x)=>s+x[2],0)/d.length:null,best:d.length?d.reduce((s,x)=>s+x[3],0)/d.length:null,map:d.length?d.reduce((s,x)=>s+x[4],0)/d.length:null,gap:d.length?d.reduce((s,x)=>s+x[4]-x[3],0)/d.length:null}})}}
 const contrasts={};for(const [sequence,key] of [["recurring","returnEarly"],["recurring","expected"],["stable","expected"],["novel","expected"],["mixed","expected"]])for(const a of arms.slice(2))for(const b of ["single_fast","raw_neutral","life20"]){if(a===b)continue;
  const differences=[];for(let seed=8900;seed<8932;seed++){const q=rows.filter(r=>r.seed===seed&&r.sequence===sequence),m=arm=>avg(q.filter(r=>r.arm===arm),key);differences.push(m(a)-m(b))}
  const mean=differences.reduce((s,v)=>s+v,0)/32,se=Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/31/32);contrasts[[sequence,key,a,b].join("/")]={mean,ci:[mean-2.04*se,mean+2.04*se],differences}
 }
 const gate={};for(const [seq,key,b,threshold] of [["novel","expected","life20",0],["novel","expected","single_fast",-.001],["recurring","returnEarly","life20",-.003],["stable","expected","life20",-.001],["mixed","expected","life20",-.001],["mixed","expected","single_fast",0]]){const k=[seq,key,"symmetric_gate",b].join("/");gate[k]=contrasts[k].ci[0]>threshold}
 const replication={};for(const [seq,key,threshold] of [["recurring","returnEarly",0],["stable","expected",-.005],["novel","expected",-.005],["mixed","expected",0]]){const k=[seq,key,"life20","raw_neutral"].join("/");replication[k]=contrasts[k].ci[0]>threshold}
 return{rows,summary,contrasts,gate,replication,promote:Object.values(gate).every(Boolean),replicated:Object.values(replication).every(Boolean)}
}
console.log(JSON.stringify(life21()));
