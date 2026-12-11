const coreFactory=require('./bai_life25_f65_core');
function life29(coreFactory){
 const {make,rng}=coreFactory(),N=32,D=529,arms=["parallel_direct","parallel_live","parallel_frozen","single_direct","random_direct","oracle_direct"],rows=[],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const clip=(x,l=-1,h=1)=>Math.max(l,Math.min(h,x)),sig=x=>1/(1+Math.exp(-x)),sc=new Float64Array(D).fill(1/Math.sqrt(D)),pairs=[];
 sc[0]=1/Math.sqrt(137);for(let i=0;i<16;i++)sc[1+i]=sc[0];for(let i=0,j=33;i<N;i++)for(let k=i+1;k<N;k++,j++){pairs.push([i,k,j]);if(k<16)sc[j]=sc[0]}
 if(pairs.length!==496)throw Error("feature count");
 for(let seed=9700;seed<9716;seed++)for(const env of ["original","balanced"]){
  const episodes=[];
  for(let phase=0;phase<3;phase++)for(const evaluation of [false,true]){
   const r=rng((Math.imul(seed,0x85ebca6b)+Math.imul(phase+1,0x71a8b513)+(evaluation?979:91)+(env==="balanced"?71819:0))>>>0||1),rr=rng((Math.imul(seed,0x98bfa123)+phase*97+(evaluation?121:23)+(env==="balanced"?12391:0))>>>0||1),bits=()=>Array.from({length:4},()=>r()&1?1:-1),sgn=()=>r()&1?1:-1,rule=phase===1?-1:1;
   for(let ep=0;ep<(evaluation?40:600);ep++){
    const n=evaluation?16+r()%9:6+r()%7,positions=Array.from({length:n-1},(_,i)=>i);
    for(let i=0;i<4;i++){const j=i+r()%(positions.length-i);[positions[i],positions[j]]=[positions[j],positions[i]]}
    const rel=positions.slice(0,2).sort((a,b)=>a-b),opp=positions.slice(2,4);
    const ev=Array.from({length:n},(_,k)=>{const b=bits(),m=sgn(),relevant=rel.includes(k),valid=env==="original"||relevant||opp.includes(k);return{b,m:[m,m*(relevant?rule:-rule)],valid:Number(valid),relevant,route:rr()&1}});
    const post=Array.from({length:4},()=>{const b=bits(),m=sgn();return{b,m:[m,-m*rule],valid:env==="original"?1:0,relevant:false,route:rr()&1}});
    episodes.push({phase,evaluation,ep,ev,post,noise:r()/4294967296<.85?1:-1,tie:sgn(),targetLast:ev[rel[1]].b[0],targetPair:ev[rel[0]].b[0]*ev[rel[1]].b[0]});
   }
  }
  const id=(Math.imul(seed,157)+0x71a8b513)>>>0,cache={};
  for(const name of ["live","frozen"]){
   const core=make(16,"2d",id,{scales:3}),states=[],cost=[],total=Array(3).fill(0);let steps=0;
   function step(e,freeze){const cl=Array(16).fill(null);for(let i=0;i<4;i++)cl[i]=e.b[i];cl[4]=e.m[0];cl[5]=e.m[1];cl[6]=e.valid;core.step({clamp:cl,supply:12,mode:"none",grow:false,reserveActivation:true,freeze});steps++}
   for(const e of episodes){core.s.fill(0);const freeze=e.evaluation||name==="frozen";for(const v of e.ev)step(v,freeze);states.push(Array.from(core.s));for(const v of e.post)step(v,freeze);cost.push(core.stats().cost)}
   const st=core.stats();if(st.t!==steps||st.audits!==steps)throw Error("core audit");
   for(let i=0;i<episodes.length;i++)total[episodes[i].phase]+=cost[i]-(i?cost[i-1]:0);
   cache[name]={states,total,steps};
  }
  for(const task of ["last","pair"])for(const arm of arms){
   const w=new Float64Array(D),theta=new Float64Array(5),learn=arm==="single_direct",coreName=arm==="parallel_live"?"live":arm==="parallel_frozen"?"frozen":null,stat=Array.from({length:3},()=>({train:0,early:0,late:0,test:0,trainReward:0,testReward:0,gateRel:0,gateOther:0,nRel:0,nOther:0}));
   const mem=new Float64Array(16),tr=new Float64Array(80),s=new Float64Array(N),f=new Float64Array(D),ds=new Float64Array(16),grad=new Float64Array(5);
   const active=[0,...Array.from({length:coreName?32:16},(_,i)=>i+1),...pairs.filter(([i,k])=>coreName||k<16).map(p=>p[2])],ap=pairs.filter(([i,k])=>coreName||k<16);
   function step(e,rec,st){
    if(learn){
     const z=[1,e.m[0],e.m[1],e.m[0]*e.m[1],e.valid],g=sig(theta.reduce((v,t,j)=>v+t*z[j],0));
     if(rec){if(e.relevant){st.gateRel+=g;st.nRel++}else{st.gateOther+=g;st.nOther++}}
     for(let slot=3;slot>=0;slot--)for(let i=0;i<4;i++){const ix=slot*4+i,h=mem[ix],x=slot?mem[ix-4]:e.b[i];for(let j=0;j<5;j++){const v=ix*5+j;tr[v]=(1-g)*tr[v]+(slot?g*tr[v-20]:0)+(x-h)*g*(1-g)*z[j]}mem[ix]=(1-g)*h+g*x}
     return;
    }
    if(!e.valid||(arm==="oracle_direct"&&!e.relevant))return;
    const bank=arm==="oracle_direct"?0:arm==="random_direct"?e.route:Number(e.m[0]!==e.m[1]),off=bank*8;
    for(let i=0;i<4;i++){mem[off+4+i]=mem[off+i];mem[off+i]=e.b[i]}
   }
   for(let ix=0;ix<episodes.length;ix++){
    const e=episodes[ix],st=stat[e.phase];mem.fill(0);tr.fill(0);s.fill(0);
    for(const ev of e.ev)step(ev,e.evaluation,st);
    s.set(mem);if(coreName)s.set(cache[coreName].states[ix],16);
    f[0]=sc[0];for(let i=0;i<(coreName?32:16);i++)f[1+i]=s[i]*sc[1+i];for(const [i,k,j] of ap)f[j]=s[i]*s[k]*sc[j];
    let v=0;for(const j of active)v+=w[j]*f[j];const p=clip(v),a=Math.abs(p)<1e-12?e.tie:Math.sign(p),target=task==="last"?e.targetLast:e.targetPair,correct=Number(a===target),reward=(correct?1:-1)*e.noise;
    if(e.evaluation){st.test+=correct;st.testReward+=reward}else{st.train+=correct;st.trainReward+=reward;if(e.ep<100)st.early+=correct;if(e.ep>=500)st.late+=correct}
    grad.fill(0);if(learn&&!e.evaluation){for(let i=0;i<16;i++)ds[i]=w[1+i]*sc[1+i];for(const [i,k,j] of ap){ds[i]+=w[j]*s[k]*sc[j];ds[k]+=w[j]*s[i]*sc[j]}for(let i=0;i<16;i++)for(let j=0;j<5;j++)grad[j]+=ds[i]*tr[5*i+j]}
    for(const ev of e.post)step(ev,false,st);
    if(!e.evaluation){const err=a*reward-p;for(const j of active)w[j]+=.5*err*f[j];if(learn)for(let j=0;j<5;j++)theta[j]=clip(theta[j]+.5*err*grad[j],-8,8)}
   }
   rows.push({seed,env,task,arm,theta:Array.from(theta),phases:stat.map((x,phase)=>({phase,train:x.train/600,early:x.early/100,late:x.late/100,test:x.test/40,trainReward:x.trainReward/600,testReward:x.testReward/40,gateRel:x.nRel?x.gateRel/x.nRel:null,gateOther:x.nOther?x.gateOther/x.nOther:null,energy:coreName?cache[coreName].total[phase]:null})),readoutWeights:D,effectiveReadout:active.length,coreEdges:coreName?96:0})
  }
 }
 if(rows.length!==384)throw Error("row count");
 const summary={};for(const env of ["original","balanced"])for(const task of ["last","pair","all"])for(const arm of arms)for(let phase=0;phase<3;phase++){const q=rows.filter(r=>r.env===env&&(task==="all"||r.task===task)&&r.arm===arm).map(r=>r.phases[phase]);summary[`${env}/${task}/${arm}/${phase}`]=Object.fromEntries(["train","early","late","test","trainReward","testReward","gateRel","gateOther","energy"].map(k=>[k,q[0][k]===null?null:avg(q,k)]))}
 const contrasts={};for(const [name,env,task,a,b,key,phases] of [
  ["balancedPairEarly","balanced","pair","parallel_direct","single_direct","early",[1,2]],
  ["balancedRandom","balanced","all","parallel_direct","random_direct","test",[0,1,2]],
  ["balancedPairSwitch","balanced","pair","parallel_direct","single_direct","test",[1,2]],
  ["liveDirect","all","all","parallel_live","parallel_direct","test",[0,1,2]],
  ["liveFrozen","all","all","parallel_live","parallel_frozen","test",[0,1,2]],
  ["liveEarly","balanced","pair","parallel_live","parallel_direct","early",[1,2]],
  ["originalPairEarly","original","pair","parallel_direct","single_direct","early",[1,2]],
  ["balancedOracle","balanced","all","parallel_direct","oracle_direct","test",[0,1,2]]
 ]){
  const differences=[];for(let seed=9700;seed<9716;seed++){const q=rows.filter(r=>r.seed===seed&&(env==="all"||r.env===env)&&(task==="all"||r.task===task)),m=a=>avg(q.filter(r=>r.arm===a).flatMap(r=>r.phases.filter(p=>phases.includes(p.phase))),key);differences.push(m(a)-m(b))}
  const mean=differences.reduce((a,x)=>a+x,0)/16,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/15/16);contrasts[name]={mean,ci:[mean-2.131*se,mean+2.131*se],differences}
 }
 const gate={pair1:summary["balanced/pair/parallel_direct/1"].test>=.85,pair2:summary["balanced/pair/parallel_direct/2"].test>=.85,...Object.fromEntries(["balancedPairEarly","balancedRandom","balancedPairSwitch"].map(k=>[k,contrasts[k].ci[0]>0]))};
 const f65Gate=Object.fromEntries(["liveDirect","liveFrozen","liveEarly"].map(k=>[k,contrasts[k].ci[0]>0]));
 return{rows,summary,contrasts,gate,f65Gate,promote:Object.values(gate).every(Boolean),f65Promote:Object.values(f65Gate).every(Boolean)}
}
console.log(JSON.stringify(life29(coreFactory)));
