function life13(){
 const arms=["single20","single80","bank_fifo","bank_random","bank_utility","bank_reservoir","bank_diversity","bank_combined"],tasks=["linear_stable","linear_recurring","linear_novel","interaction_stable","interaction_recurring","interaction_novel"],rows=[];
 const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
 const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]);
 const f=vectors.map(v=>{const x=[...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))];return x.map(z=>z/Math.sqrt(x.length))});
 const D=f[0].length,T=1200,clip=x=>Math.max(0,Math.min(1,x)),avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const ipairs=[[1,2],[3,4],[1,3],[2,4],[1,4],[2,3]];
 function dot(w,x){let s=.5;for(let j=0;j<D;j++)s+=w[j]*x[j];return clip(s)}
 function dist(a,b){let s=0;for(let j=0;j<D;j++)s+=(a[j]-b[j])**2;return Math.sqrt(s)}
 for(let seed=8100;seed<8124;seed++)for(let ti=0;ti<tasks.length;ti++){
  const task=tasks[ti],env=rnd(seed*17311+ti*7919+71),order=[0,1,2,3,4,5],shuffle=rnd(seed*3299+ti*1951+43),starts=[0,170,400,530,790,980,1200];
  for(let i=5;i>0;i--){let j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  const episodes=Array.from({length:T},(_,t)=>{
   const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0,block=starts.findIndex((v,i)=>i>0&&t<v)-1,rule=order[task.endsWith("stable")?0:task.endsWith("recurring")?[0,1,0,2,1,0][block]:block];
   const val=i=>task.startsWith("interaction")?vectors[i][ipairs[rule][0]]*vectors[i][ipairs[rule][1]]:vectors[i][rule+1];
   const p=[a,b].map(i=>val(i)>0?.8:.2);return{ids:[a,b],p,r:p.map(q=>Number(env()<q))}
  });
  for(const arm of arms){
   const rng=rnd(seed*49999+ti*1237+29),evrng=rnd(seed*6197+ti*31+17),current={w:new Float64Array(D),loss:0},bank=[],isBank=arm.startsWith("bank"),rate=arm==="single20"?.2:.8;
   let expected=[],actual=[],oracle=[],mass=0,reuse=0,snapshots=0,evictions=0,skips=0,peakSlots=0,eligible=0,rejected=0;
   for(let t=0;t<T;t++){
    const ep=episodes[t],models=[current,...bank],minloss=Math.min(...models.map(m=>m.loss)),unnorm=models.map(m=>Math.exp(minloss-m.loss)),sum=unnorm.reduce((s,x)=>s+x,0),mix=unnorm.map(x=>x/sum);
    const pp=ep.ids.map(id=>models.map(m=>dot(m.w,f[id])));
    const p=pp.map(v=>v.reduce((s,x,j)=>s+x*mix[j],0));
    const explore=rng(),tie=rng(),a=arm==="random"||explore<.1||Math.abs(p[0]-p[1])<1e-12?Number(tie>=.5):Number(p[1]>p[0]),id=ep.ids[a],r=ep.r[a];
    expected.push(ep.p[a]);actual.push(r);oracle.push(Math.max(...ep.p));
    if(isBank){mass+=1-mix[0];reuse+=Number(mix.slice(1).some(x=>x>mix[0]))}
    const err=r-pp[a][0],err2=err*err;
    if(arm!=="random"){
     for(let k=0;k<models.length;k++){let e=(r-pp[a][k])**2;models[k].loss=.95*models[k].loss+e;if(k>0)models[k].utility=.995*models[k].utility+Math.max(0,err2-e)}
     for(let j=0;j<D;j++)current.w[j]+=rate*err*f[id][j];
    }
    if(isBank&&(t+1)%47===0){
     if(bank.some(m=>dist(m.w,current.w)<=.25))skips++;
     else{
      eligible++;
      const candidate={w:current.w.slice(),loss:current.loss,utility:0,born:t+1};
      let admit=true;
      if(bank.length===4){
       let k=0;
       if(arm==="bank_random"||arm==="bank_reservoir"){
        if(arm==="bank_reservoir"&&evrng()>=4/eligible)admit=false;
        if(admit)k=Math.floor(evrng()*bank.length);
       }else if(arm==="bank_utility"){
        for(let j=1;j<bank.length;j++)if(bank[j].utility<bank[k].utility-1e-12)k=j;
       }else if(arm==="bank_diversity"||arm==="bank_combined"){
        const pool=[...bank,candidate],us=bank.map(m=>m.utility/(1+m.utility)).sort((a,b)=>a-b);
        const prior=(us[1]+us[2])/2;
        let best=-Infinity;
        for(let drop=0;drop<5;drop++){
         const keep=pool.filter((_,j)=>j!==drop);
         const diversity=keep.reduce((s,m)=>s+Math.min(2,...keep.filter(n=>n!==m).map(n=>dist(m.w,n.w)))/2,0)/4;
         const utility=keep.reduce((s,m)=>s+(m===candidate?prior:m.utility/(1+m.utility)),0)/4;
         const score=arm==="bank_diversity"?diversity:.5*diversity+.5*utility;
         if(score>best+1e-12||(Math.abs(score-best)<=1e-12&&pool[drop].born<pool[k].born)){best=score;k=drop}
        }
        if(k===4)admit=false;
       }
       if(admit){bank.splice(k,1);evictions++}
      }
      if(admit){bank.push(candidate);snapshots++;peakSlots=Math.max(peakSlots,bank.length)}else rejected++;
     }
    }
   }
   const mean=(x,a,b)=>x.slice(a,b).reduce((s,v)=>s+v,0)/(b-a);
   const early=Array.from({length:6},(_,k)=>mean(expected,starts[k],starts[k]+50)),late=Array.from({length:6},(_,k)=>mean(expected,starts[k+1]-50,starts[k+1]));
   const pairDistances=bank.flatMap((m,i)=>bank.slice(i+1).map(n=>dist(m.w,n.w)));
   rows.push({seed,task,arm,expected:mean(expected,0,T),actual:mean(actual,0,T),oracle:mean(oracle,0,T),returnEarly:(early[2]+early[4]+early[5])/3,early,late,archiveMass:mass/T,reuseFraction:reuse/T,snapshots,evictions,skips,eligible,rejected,meanPairDistance:pairDistances.length?pairDistances.reduce((s,v)=>s+v,0)/pairDistances.length:0,peakSlots,finalSlots:bank.length,coefficientCapacity:arm==="random"?0:D*(isBank?5:1)})
  }
 }
 const summary=tasks.map(task=>({task,arms:Object.fromEntries(arms.map(arm=>{let r=rows.filter(x=>x.task===task&&x.arm===arm);return[arm,{expected:avg(r,"expected"),actual:avg(r,"actual"),oracle:avg(r,"oracle"),returnEarly:avg(r,"returnEarly"),early:[0,1,2,3,4,5].map(k=>r.reduce((s,x)=>s+x.early[k],0)/r.length),late:[0,1,2,3,4,5].map(k=>r.reduce((s,x)=>s+x.late[k],0)/r.length),archiveMass:avg(r,"archiveMass"),reuseFraction:avg(r,"reuseFraction"),snapshots:avg(r,"snapshots"),evictions:avg(r,"evictions"),peakSlots:avg(r,"peakSlots"),rejected:avg(r,"rejected"),meanPairDistance:avg(r,"meanPairDistance")}]}))}));
 const contrasts={};for(const b of ["bank_diversity","bank_reservoir","bank_random","bank_fifo","single80","single20","bank_utility"]){let ds=[];for(let seed=8100;seed<8124;seed++){const q=rows.filter(r=>r.seed===seed&&r.task.endsWith("recurring"));ds.push(avg(q.filter(r=>r.arm==="bank_combined"),"returnEarly")-avg(q.filter(r=>r.arm===b),"returnEarly"))}const m=ds.reduce((s,x)=>s+x,0)/24,se=Math.sqrt(ds.reduce((s,x)=>s+(x-m)**2,0)/23/24);contrasts["combined_vs_"+b]={mean:m,ci:[m-2.069*se,m+2.069*se],differences:ds}}
 return{rows,summary,contrasts}
}
console.log(JSON.stringify(life13(),null,2));
