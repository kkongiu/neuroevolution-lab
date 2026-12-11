const coreFactory=require('./bai_life25_f65_core');
function life26(coreFactory){
 const {make,rng}=coreFactory(),N=16,D=137,scale=Math.sqrt(D),arms=["f65","f65_gate","direct_gate","fixed_half","hard_gate","shuffled_marker"],rows=[],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const clip=(x,l=-1,h=1)=>Math.max(l,Math.min(h,x)),sig=x=>1/(1+Math.exp(-x)),features=s=>{const f=[1,...s];for(let i=0;i<N;i++)for(let j=i+1;j<N;j++)f.push(s[i]*s[j]);return f.map(x=>x/scale)};
 for(let seed=9400;seed<9424;seed++)for(const task of ["linear","xor"]){
  const r=rng((Math.imul(seed,0x85ebca6b)+91)>>>0),sr=rng((Math.imul(seed,0x71a8b513)+971)>>>0),bits=()=>Array.from({length:4},()=>r()&1?1:-1),marker=()=>r()&1?1:-1,sh=()=>[sr()&1?1:-1,sr()&1?1:-1];
  const episodes=Array.from({length:520},(_,ep)=>{const n=ep<460?5+r()%8:16+r()%9,rel=r()%(n-1),d0=r()%(n-1),dec=d0>=rel?d0+1:d0;const ev=Array.from({length:n},(_,k)=>{const b=bits(),m=marker();return{b,m:[m,k===rel?m:-m],sh:sh()}});const post=Array.from({length:4},()=>{const b=bits(),m=marker();return{b,m:[m,-m],sh:sh()}});return{ev,post,rel,dec,target:task==="linear"?ev[rel].b[0]:ev[rel].b[0]*ev[rel].b[1],noise:r()/4294967296<.85?1:-1,tie:marker()}});
  const id=(Math.imul(seed,157)+0x71a8b513)>>>0;
  for(const arm of arms){
   const core=make(N,"2d",id,{scales:3}),w=new Float64Array(D),theta=new Float64Array(4),s=new Float64Array(N),h=new Float64Array(4),trace=Array.from({length:4},()=>new Float64Array(4)),isCore=arm!=="direct_gate",hasGate=arm!=="f65",learn=["f65_gate","direct_gate","shuffled_marker"].includes(arm);
   let train=0,test=0,transfer=0,trainReward=0,testReward=0,transferReward=0,steps=0,gateRel=0,gateOther=0,nRel=0,nOther=0;
   function step(e,evaluation,rel,record){
    const cl=Array(N).fill(null);for(let i=0;i<4;i++)cl[i]=e.b[i];cl[4]=e.m[0];cl[5]=e.m[1];
    if(isCore){core.step({clamp:cl,supply:12,mode:"none",grow:false,reserveActivation:true,freeze:evaluation});s.set(core.s);steps++}else s.fill(0);
    if(!hasGate)return;
    const m=arm==="shuffled_marker"?e.sh:e.m,z=[1,m[0],m[1],m[0]*m[1]],g=arm==="hard_gate"?Number(m[0]===m[1]):arm==="fixed_half"?.5:sig(theta.reduce((a,v,j)=>a+v*z[j],0));
    if(record){if(rel){gateRel+=g;nRel++}else{gateOther+=g;nOther++}}
    for(let i=0;i<4;i++){const old=h[i];for(let j=0;j<4;j++)trace[i][j]=(1-g)*trace[i][j]+(e.b[i]-old)*g*(1-g)*z[j];h[i]=(1-g)*old+g*e.b[i];s[12+i]=h[i]}
   }
   for(let ep=0;ep<520;ep++){
    const e=episodes[ep],evaluation=ep>=400;s.fill(0);core.s.fill(0);h.fill(0);for(const row of trace)row.fill(0);
    for(let k=0;k<e.ev.length;k++)step(e.ev[k],evaluation,k===e.rel,evaluation);
    const f=features(s),p=clip(w.reduce((a,v,j)=>a+v*f[j],0)),a=Math.abs(p)<1e-12?e.tie:Math.sign(p),correct=Number(a===e.target),reward=(correct?1:-1)*e.noise;
    if(ep<400){train+=correct;trainReward+=reward}else if(ep<460){test+=correct;testReward+=reward}else{transfer+=correct;transferReward+=reward}
    const grad=new Float64Array(4);
    if(learn&&!evaluation){
     const ds=new Float64Array(N);for(let i=0;i<N;i++)ds[i]=w[1+i]/scale;
     let j=17;for(let i=0;i<N;i++)for(let k=i+1;k<N;k++,j++){ds[i]+=w[j]*s[k]/scale;ds[k]+=w[j]*s[i]/scale}
     for(let i=0;i<4;i++)for(let k=0;k<4;k++)grad[k]+=ds[12+i]*trace[i][k];
    }
    for(const ev of e.post)step(ev,evaluation,false,false);
    if(!evaluation){const err=a*reward-p;for(let j=0;j<D;j++)w[j]+=.5*err*f[j];if(learn)for(let k=0;k<4;k++)theta[k]=clip(theta[k]+.5*err*grad[k],-8,8)}
   }
   const st=core.stats();if(isCore&&(st.t!==steps||st.audits!==steps))throw Error("core audit");
   rows.push({seed,task,arm,train:train/400,test:test/60,transfer:transfer/60,trainReward:trainReward/400,testReward:testReward/60,transferReward:transferReward/60,gateRel:nRel?gateRel/nRel:null,gateOther:nOther?gateOther/nOther:null,theta:Array.from(theta),energy:isCore?st.cost:null,steps,edges:isCore?96:0,readoutWeights:D,gateWeights:learn?4:0});
  }
 }
 if(rows.length!==288)throw Error("row count");
 const summary={};for(const task of ["linear","xor","all"])for(const arm of arms){const q=rows.filter(r=>(task==="all"||r.task===task)&&r.arm===arm);summary[`${task}/${arm}`]=Object.fromEntries(["train","test","transfer","gateRel","gateOther","energy"].map(k=>[k,q[0][k]===null?null:avg(q,k)]))}
 const contrasts={};for(const b of arms.filter(a=>a!=="f65_gate")){const differences=[];for(let seed=9400;seed<9424;seed++){const q=rows.filter(r=>r.seed===seed);differences.push(avg(q.filter(r=>r.arm==="f65_gate"),"transfer")-avg(q.filter(r=>r.arm===b),"transfer"))}const mean=differences.reduce((a,x)=>a+x,0)/24,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/23/24);contrasts[b]={mean,ci:[mean-2.069*se,mean+2.069*se],differences}}
 const gate=Object.fromEntries(["f65","fixed_half","shuffled_marker","direct_gate"].map(b=>[b,contrasts[b].ci[0]>(b==="direct_gate"?-.02:0)]));for(const task of ["linear","xor"])gate[task]=summary[`${task}/f65_gate`].transfer>=.75;
 return {rows,summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
console.log(JSON.stringify(life26(coreFactory)));
