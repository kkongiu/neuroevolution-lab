const coreFactory=require('./bai_life25_f65_core');
function life28(coreFactory){
 const {make,rng}=coreFactory(),N=24,D=301,arms=["f65_live","f65_frozen","direct","f65_fixed_half","f65_oracle"],rows=[],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const clip=(x,l=-1,h=1)=>Math.max(l,Math.min(h,x)),sig=x=>1/(1+Math.exp(-x)),sc=new Float64Array(D).fill(1/Math.sqrt(D)),pairs=[];
 sc[0]=1/Math.sqrt(37);for(let i=0;i<8;i++)sc[1+i]=sc[0];for(let i=0,j=25;i<N;i++)for(let k=i+1;k<N;k++,j++){pairs.push([i,k,j]);if(k<8)sc[j]=sc[0]}
 if(pairs.length!==276)throw Error("feature count");
 for(let seed=9600;seed<9616;seed++){
  const episodes=[];
  for(let phase=0;phase<3;phase++)for(const evaluation of [false,true]){
   const r=rng((Math.imul(seed,0x85ebca6b)+Math.imul(phase+1,0x71a8b513)+(evaluation?979:91))>>>0||1),bits=()=>Array.from({length:4},()=>r()&1?1:-1),sgn=()=>r()&1?1:-1,rule=phase===1?-1:1;
   for(let ep=0;ep<(evaluation?40:600);ep++){
    const n=evaluation?16+r()%9:6+r()%7,p=r()%(n-1),q0=r()%(n-2),q=q0>=p?q0+1:q0,rel=[Math.min(p,q),Math.max(p,q)];
    const ev=Array.from({length:n},(_,k)=>{const b=bits(),m=sgn(),relevant=rel.includes(k);return{b,m:[m,m*(relevant?rule:-rule)],relevant}});
    const post=Array.from({length:4},()=>{const b=bits(),m=sgn();return{b,m:[m,-m*rule],relevant:false}});
    episodes.push({phase,evaluation,ep,ev,post,rel,noise:r()/4294967296<.85?1:-1,tie:sgn(),targetLast:ev[rel[1]].b[0],targetPair:ev[rel[0]].b[0]*ev[rel[1]].b[0]});
   }
  }
  // Core is reward-blind; all live arms and both tasks see the identical sequence.
  // Cache exact decision-time states; advance post-action and heldout core steps as specified.
  const id=(Math.imul(seed,157)+0x71a8b513)>>>0,cache={};
  for(const name of ["live","frozen"]){
   const core=make(16,"2d",id,{scales:3}),states=[],cost=[],total=Array(3).fill(0);let steps=0;
   function step(e,freeze){const cl=Array(16).fill(null);for(let i=0;i<4;i++)cl[i]=e.b[i];cl[4]=e.m[0];cl[5]=e.m[1];core.step({clamp:cl,supply:12,mode:"none",grow:false,reserveActivation:true,freeze});steps++}
   for(const e of episodes){core.s.fill(0);const freeze=e.evaluation||name==="frozen";for(const v of e.ev)step(v,freeze);states.push(Array.from(core.s));for(const v of e.post)step(v,freeze);cost.push(core.stats().cost)}
   const st=core.stats();if(st.t!==steps||st.audits!==steps)throw Error("core audit");
   for(let i=0;i<episodes.length;i++)total[episodes[i].phase]+=cost[i]-(i?cost[i-1]:0);
   cache[name]={states,total,steps};
  }
  for(const task of ["last","pair"])for(const arm of arms){
   const w=new Float64Array(D),theta=new Float64Array(4),learn=!["f65_fixed_half","f65_oracle"].includes(arm),coreName=arm==="direct"?null:arm==="f65_frozen"?"frozen":"live",stat=Array.from({length:3},()=>({train:0,early:0,late:0,test:0,gateRel:0,gateOther:0,nRel:0,nOther:0,trainReward:0,testReward:0}));
   const mem=new Float64Array(8),tr=new Float64Array(32),s=new Float64Array(N),f=new Float64Array(D),ds=new Float64Array(8),grad=new Float64Array(4);
   function step(e,rec,st){
    const z=[1,e.m[0],e.m[1],e.m[0]*e.m[1]],g=arm==="f65_oracle"?Number(e.relevant):arm==="f65_fixed_half"?.5:sig(theta[0]+theta[1]*z[1]+theta[2]*z[2]+theta[3]*z[3]);
    if(rec){if(e.relevant){st.gateRel+=g;st.nRel++}else{st.gateOther+=g;st.nOther++}}
    for(let i=0;i<4;i++){const h=mem[i],k=mem[i+4],x=e.b[i];for(let j=0;j<4;j++){const a=tr[4*i+j],b=tr[4*(i+4)+j],gg=g*(1-g)*z[j];tr[4*(i+4)+j]=(1-g)*b+g*a+(h-k)*gg;tr[4*i+j]=(1-g)*a+(x-h)*gg}mem[i+4]=(1-g)*k+g*h;mem[i]=(1-g)*h+g*x}
   }
   for(let ix=0;ix<episodes.length;ix++){
    const e=episodes[ix],st=stat[e.phase];mem.fill(0);tr.fill(0);s.fill(0);
    for(const ev of e.ev)step(ev,e.evaluation,st);
    s.set(mem);if(coreName)s.set(cache[coreName].states[ix],8);
    f[0]=sc[0];for(let i=0;i<N;i++)f[1+i]=s[i]*sc[1+i];for(const [i,k,j] of pairs)f[j]=s[i]*s[k]*sc[j];
    let v=0;for(let j=0;j<D;j++)v+=w[j]*f[j];const p=clip(v),a=Math.abs(p)<1e-12?e.tie:Math.sign(p),target=task==="last"?e.targetLast:e.targetPair,correct=Number(a===target),reward=(correct?1:-1)*e.noise;
    if(e.evaluation){st.test+=correct;st.testReward+=reward}else{st.train+=correct;st.trainReward+=reward;if(e.ep<100)st.early+=correct;if(e.ep>=500)st.late+=correct}
    grad.fill(0);if(learn&&!e.evaluation){for(let i=0;i<8;i++)ds[i]=w[1+i]*sc[1+i];for(const [i,k,j] of pairs){if(i<8)ds[i]+=w[j]*s[k]*sc[j];if(k<8)ds[k]+=w[j]*s[i]*sc[j]}for(let i=0;i<8;i++)for(let j=0;j<4;j++)grad[j]+=ds[i]*tr[4*i+j]}
    for(const ev of e.post)step(ev,false,st);
    if(!e.evaluation){const err=a*reward-p;for(let j=0;j<D;j++)w[j]+=.5*err*f[j];if(learn)for(let j=0;j<4;j++)theta[j]=clip(theta[j]+.5*err*grad[j],-8,8)}
   }
   rows.push({seed,task,arm,theta:Array.from(theta),phases:stat.map((x,phase)=>({phase,train:x.train/600,early:x.early/100,late:x.late/100,test:x.test/40,trainReward:x.trainReward/600,testReward:x.testReward/40,gateRel:x.gateRel/x.nRel,gateOther:x.gateOther/x.nOther,energy:coreName?cache[coreName].total[phase]:null})),readoutWeights:D,effectiveMemoryFeatures:37,coreEdges:coreName?96:0})
  }
 }
 if(rows.length!==160)throw Error("row count");
 const summary={};for(const task of ["last","pair","all"])for(const arm of arms)for(let phase=0;phase<3;phase++){const q=rows.filter(r=>(task==="all"||r.task===task)&&r.arm===arm).map(r=>r.phases[phase]);summary[`${task}/${arm}/${phase}`]=Object.fromEntries(["train","early","late","test","gateRel","gateOther","energy"].map(k=>[k,q[0][k]===null?null:avg(q,k)]))}
 const contrasts={};for(const b of arms.filter(a=>a!=="f65_live"))for(const [key,phases] of [["test",[0,1,2]],["early",[1,2]],["test",[1,2]]]){
  const differences=[];for(let seed=9600;seed<9616;seed++){const q=rows.filter(r=>r.seed===seed),m=a=>avg(q.filter(r=>r.arm===a).flatMap(r=>r.phases.filter(p=>phases.includes(p.phase))),key);differences.push(m("f65_live")-m(b))}
  const mean=differences.reduce((a,x)=>a+x,0)/16,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/15/16);contrasts[[key,phases.join(""),b].join("/")]={mean,ci:[mean-2.131*se,mean+2.131*se],differences}
 }
 const gate={direct:contrasts["test/012/direct"].ci[0]>0,frozen:contrasts["test/012/f65_frozen"].ci[0]>0,early:contrasts["early/12/direct"].ci[0]>0};for(const task of ["last","pair"])for(const phase of [1,2])gate[task+phase]=summary[`${task}/f65_live/${phase}`].test>=.75;
 return{rows,summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
console.log(JSON.stringify(life28(coreFactory)));
