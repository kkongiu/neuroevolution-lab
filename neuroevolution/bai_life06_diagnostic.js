function life06(){
 const A=5,T=1200,lams=[.8,.95,.99],names=["random","short","medium","long","fixed_mix","random_scale","selector"],scenarios=["immediate","delay20","delay60","mixed","sparse_mixed"];
 function rng(seed){let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
 const clip=(x,l=-1,h=1)=>Math.max(l,Math.min(h,x)),zeros=()=>new Float64Array(10),rows=[];
 for(let seed=7800;seed<=7815;seed++)for(const scenario of scenarios){
  const ex=rng(seed*7411+51),eligible=Array.from({length:T},()=>scenario!=="sparse_mixed"||ex()<.2);
  const delays=Array.from({length:T},(_,t)=>scenario==="immediate"?0:scenario==="delay20"?20:scenario==="delay60"?60:Math.floor(t/300)%2?60:0);
  for(const name of names){
   const random=rng(seed*47129+71),selectRandom=rng(seed*6197+17),w=zeros(),tr=lams.map(zeros),pred=lams.map(zeros),loss=[0,0,0],mixSum=[0,0,0],predLoss=[0,0,0],queue=new Float64Array(T+60),counts=[0,0,0,0,0];
   let base=0,early=0,late=0,lateReward=0,totalReward=0;
   for(let t=0;t<T;t++){
    const x=(Math.floor(t/120)%2)?-1:1,target=x===1?1:2;
    const logits=Array.from({length:A},(_,i)=>w[2*i]*x+w[2*i+1]),m=Math.max(...logits),p=logits.map(v=>Math.exp(v-m)),z=p.reduce((a,b)=>a+b,0);for(let i=0;i<A;i++)p[i]/=z;
    let u=random(),a=A-1;for(let i=0;i<A;i++){u-=p[i];if(u<0){a=i;break}}counts[a]++;
    let correct=Number(a===target);if(t<300)early+=correct;if(t>=T-300)late+=correct;
    for(let k=0;k<3;k++)for(let i=0;i<A;i++){let g=(Number(i===a)-p[i])/17;tr[k][2*i]=lams[k]*tr[k][2*i]+g*x;tr[k][2*i+1]=lams[k]*tr[k][2*i+1]+g}
    let mix=[0,0,0];
    if(name==="selector"){let b=Math.min(...loss),q=loss.map(v=>Math.exp(b-v)),s=q.reduce((a,b)=>a+b,0);mix=q.map(v=>.95*v/s+.05/3)}
    else if(name==="random_scale")mix[Math.floor(selectRandom()*3)]=1;
    else if(name==="fixed_mix"||name==="random")mix.fill(1/3);
    else mix[["short","medium","long"].indexOf(name)]=1;
    for(let k=0;k<3;k++)mixSum[k]+=mix[k];
    if(eligible[t]&&correct)queue[t+delays[t]]+=1;
    const reward=Math.min(1,queue[t]),adv=reward-base;totalReward+=reward;if(t>=T-300)lateReward+=reward;
    if(name!=="random")for(let j=0;j<10;j++){let g=0;for(let k=0;k<3;k++)g+=mix[k]*tr[k][j];w[j]=clip(w[j]+.08*adv*g,-2,2)}
    for(let k=0;k<3;k++){
     let norm=Math.sqrt(tr[k].reduce((s,v)=>s+v*v,0)+1e-8),prediction=0;
     for(let j=0;j<10;j++)prediction+=pred[k][j]*tr[k][j]/norm;
     prediction=clip(prediction);let err=adv-prediction;
     loss[k]=.995*loss[k]+err*err;predLoss[k]+=err*err;
     for(let j=0;j<10;j++)pred[k][j]=clip(pred[k][j]+.1*err*tr[k][j]/norm,-2,2);
    }
    base=.98*base+.02*reward;
   }
   rows.push({seed,scenario,arm:name,early:early/300,late:late/300,lateReward:lateReward/300,totalReward:totalReward/T,mix:mixSum.map(x=>x/T),predLoss:predLoss.map(x=>x/T),maxWeight:Math.max(...Array.from(w,Math.abs)),counts})
  }
 }
 const avg=(r,key)=>r.reduce((s,x)=>s+x[key],0)/r.length,summary=scenarios.map(s=>({scenario:s,arms:Object.fromEntries(names.map(a=>{let r=rows.filter(x=>x.scenario===s&&x.arm===a);return[a,{late:avg(r,"late"),early:avg(r,"early"),lateReward:avg(r,"lateReward"),mix:[0,1,2].map(k=>r.reduce((s,x)=>s+x.mix[k],0)/r.length)}]}))}));
 const contrasts={};for(const a of ["fixed_mix","random_scale","short","medium","long","random"]){let d=[];for(let seed=7800;seed<=7815;seed++){let r=rows.filter(x=>x.seed===seed&&x.scenario!=="immediate");d.push(avg(r.filter(x=>x.arm==="selector"),"late")-avg(r.filter(x=>x.arm===a),"late"))}const m=d.reduce((s,x)=>s+x,0)/16,se=Math.sqrt(d.reduce((s,x)=>s+(x-m)**2,0)/15/16);contrasts[a]={mean:m,ci:[m-2.131*se,m+2.131*se],differences:d}}
 return {rows,summary,contrasts}
}
console.log(JSON.stringify(life06(),null,2));
