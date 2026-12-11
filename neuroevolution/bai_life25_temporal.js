const coreFactory=require('./bai_life25_f65_core');
function life25(coreFactory){
 const {make,graph,rng}=coreFactory(),N=16,D=137,arms=["f65","frozen","single_scale","tanh","cue_hold","no_eligibility"],rows=[],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const clip=x=>Math.max(-1,Math.min(1,x)),features=s=>{const f=[1,...s];for(let i=0;i<N;i++)for(let j=i+1;j<N;j++)f.push(s[i]*s[j]);return f.map(x=>x/Math.sqrt(D))};
 for(let seed=9300;seed<9316;seed++)for(const task of ["linear","xor"])for(const delay of [0,4,12]){
  const r=rng((Math.imul(seed,0x85ebca6b)+91)>>>0),bits=()=>Array.from({length:4},()=>r()&1?1:-1),episodes=Array.from({length:180},()=>{const cue=bits(),dist=Array.from({length:12},bits),post=Array.from({length:4},bits),noise=r()/4294967296<.85?1:-1,tie=r()&1?1:-1;return{cue,dist,post,noise,tie,target:task==="linear"?cue[0]:cue[0]*cue[1]}});
  const id=(Math.imul(seed,157)+0x71a8b513)>>>0;
  for(const arm of arms){
   const core=make(N,"2d",id,{scales:arm==="single_scale"?1:3}),w=new Float64Array(D),s=new Float64Array(N),isCore=!["tanh","cue_hold"].includes(arm),adj=graph(N,"2d");
   let train=0,test=0,trainReward=0,testReward=0,nonzero=0,steps=0,energy=0,signal=0;
   function step(b,mark,evaluation){
    const cl=Array(N).fill(null);for(let i=0;i<4;i++)cl[i]=b[i];cl[4]=mark;
    if(isCore){core.step({clamp:cl,supply:12,mode:"none",grow:false,reserveActivation:true,freeze:evaluation||arm==="frozen"});s.set(core.s)}
    else if(arm==="cue_hold"){if(mark===1){s.fill(0);s.set(b)}}
    else {const old=s.slice();for(let i=0;i<5;i++)old[i]=cl[i];for(let i=0;i<N;i++)s[i]=i<5?cl[i]:Math.tanh(adj[i].reduce((a,j,k)=>a+core.edges[i][k].w*old[j],0)/2)}
    steps++;nonzero+=s.reduce((a,x)=>a+Number(x!==0),0);
   }
   for(let ep=0;ep<180;ep++){
    const e=episodes[ep],evaluation=ep>=120;s.fill(0);core.s.fill(0);
    step(e.cue,1,evaluation);for(let k=0;k<delay;k++)step(e.dist[k],-1,evaluation);
    const f=features(s),p=clip(w.reduce((a,v,j)=>a+v*f[j],0)),a=Math.abs(p)<1e-12?e.tie:Math.sign(p),correct=Number(a===e.target),reward=(correct?1:-1)*e.noise;
    if(evaluation){test+=correct;testReward+=reward}else{train+=correct;trainReward+=reward}
    for(const b of e.post)step(b,-1,evaluation);
    if(!evaluation){const x=arm==="no_eligibility"?features(s):f,pr=clip(w.reduce((a,v,j)=>a+v*x[j],0));for(let j=0;j<D;j++)w[j]+=.5*(a*reward-pr)*x[j]}
   }
   const st=core.stats();if(isCore){energy=st.cost;signal=st.signals;if(st.t!==steps||st.audits!==steps)throw Error("step audit")}
   rows.push({seed,task,delay,arm,train:train/120,test:test/60,trainReward:trainReward/120,testReward:testReward/60,steps,nonzero:nonzero/steps,energy:isCore?energy:null,signals:isCore?signal:null,edges:arm==="cue_hold"?0:core.edges.flat().length,readoutWeights:D,coreScales:isCore?(arm==="single_scale"?1:3):null})
  }
 }
 if(rows.length!==576)throw Error("row count");
 const summary={};for(const task of ["linear","xor"])for(const delay of [0,4,12])for(const arm of arms){const q=rows.filter(r=>r.task===task&&r.delay===delay&&r.arm===arm);summary[`${task}/${delay}/${arm}`]={test:avg(q,"test"),train:avg(q,"train"),energy:q[0].energy===null?null:avg(q,"energy"),nonzero:avg(q,"nonzero")}}
 const contrasts={};for(const b of arms.slice(1)){const differences=[];for(let seed=9300;seed<9316;seed++){const q=rows.filter(r=>r.seed===seed&&r.delay>0);differences.push(avg(q.filter(r=>r.arm==="f65"),"test")-avg(q.filter(r=>r.arm===b),"test"))}const mean=differences.reduce((a,x)=>a+x,0)/16,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/15/16);contrasts[b]={mean,ci:[mean-2.131*se,mean+2.131*se],differences}}
 const gate=Object.fromEntries(["frozen","tanh","single_scale","no_eligibility"].map(b=>[b,contrasts[b].ci[0]>0]));return{rows,summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
console.log(JSON.stringify(life25(coreFactory)));
