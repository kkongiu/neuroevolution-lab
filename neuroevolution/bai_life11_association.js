function life11(coreFactory){
 const core=coreFactory(),arms=["random","table","raw","quadratic","bai_near","bai_full"],tasks=["linear_stable","linear_reversal","interaction_stable","interaction_reversal"],rows=[],encoding=[];
 const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
 const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]);
 const normalize=x=>{let n=Math.sqrt(x.reduce((s,v)=>s+v*v,0));return x.map(v=>v/n)};
 const raw=vectors.map(normalize),quadratic=vectors.map(v=>normalize([...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))]));
 const clip=x=>Math.max(0,Math.min(1,x));
 const avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 for(let seed=7900;seed<7924;seed++){
  const near=[],full=[];let cost=0,active=0;
  for(const x of vectors){
   const b=core.make(64,"2d",seed*971+17,{scales:1,initialEnergy:0});
   const clamp=Array(64).fill(null);x.forEach((v,i)=>{clamp[2*i]=Math.abs(v)>=.25?Math.sign(v):0;clamp[2*i+1]=Math.abs(v)>=.75?Math.sign(v):0});
   for(let j=0;j<2;j++)b.step({clamp,supply:12,mode:"none",plastic:false,grow:false,freeze:true,reserveActivation:true});
   const f=Array.from(b.s.slice(16)),n=[...b.s.slice(16,24),...b.s.slice(56,64)];near.push(n);full.push(f);active+=f.filter(Boolean).length;cost+=b.stats().cost;
  }
  function collisions(f){const g=new Map();f.forEach((v,i)=>{const k=v.join(",");if(!g.has(k))g.set(k,[]);g.get(k).push(i)});return {unique:g.size,ambiguousLinear:[...g.values()].filter(a=>new Set(a.map(i=>vectors[i][1])).size>1).length,ambiguousInteraction:[...g.values()].filter(a=>new Set(a.map(i=>vectors[i][1]*vectors[i][2])).size>1).length}}
  encoding.push({seed,near:collisions(near),full:collisions(full),activeFraction:active/(128*48),cost});
  const features={raw,quadratic,bai_near:near.map(v=>normalize([1,...v])),bai_full:full.map(v=>normalize([1,...v]))};
  for(let ti=0;ti<tasks.length;ti++){
   const task=tasks[ti],env=rnd(seed*17311+ti*7919+71),episodes=Array.from({length:1200},(_,t)=>{
    const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0;
    const sign=task.endsWith("reversal")&&t>=400&&t<800?-1:1;
    const prob=i=>sign*vectors[i][1]*(task.startsWith("interaction")?vectors[i][2]:1)>0?.8:.2;
    const p=[prob(a),prob(b)];return{ids:[a,b],p,r:p.map(q=>Number(env()<q))}
   });
   for(const arm of arms){
    const rng=rnd(seed*49999+ti*1237+29),f=features[arm],w=f?new Float64Array(f[0].length):null,table=new Float64Array(128).fill(.5),expected=[],actual=[],oracle=[];
    const predict=id=>arm==="table"?table[id]:f?clip(.5+w.reduce((s,v,j)=>s+v*f[id][j],0)):.5;
    for(const ep of episodes){
     const p=ep.ids.map(predict),explore=rng(),tie=rng(),a=arm==="random"||explore<.1||Math.abs(p[0]-p[1])<1e-12?Number(tie>=.5):Number(p[1]>p[0]),id=ep.ids[a],r=ep.r[a];
     if(arm==="table")table[id]+=.2*(r-table[id]);else if(w)for(let j=0;j<w.length;j++)w[j]+=.2*(r-p[a])*f[id][j];
     expected.push(ep.p[a]);actual.push(r);oracle.push(Math.max(...ep.p));
    }
    const mean=(x,a,b)=>x.slice(a,b).reduce((s,v)=>s+v,0)/(b-a);
    rows.push({seed,task,arm,expected:mean(expected,0,1200),actual:mean(actual,0,1200),oracle:mean(oracle,0,1200),regret:mean(oracle,0,1200)-mean(expected,0,1200),stableLast300:mean(expected,900,1200),post:mean(expected,400,1200),phaseEarly:[0,400,800].map(t=>mean(expected,t,t+100)),phaseLate:[400,800,1200].map(t=>mean(expected,t-100,t))});
   }
  }
 }
 const summary=tasks.map(task=>({task,arms:Object.fromEntries(arms.map(arm=>{let r=rows.filter(x=>x.task===task&&x.arm===arm);return[arm,{expected:avg(r,"expected"),actual:avg(r,"actual"),oracle:avg(r,"oracle"),post:avg(r,"post"),stableLast300:avg(r,"stableLast300"),phaseEarly:[0,1,2].map(k=>r.reduce((s,x)=>s+x.phaseEarly[k],0)/r.length),phaseLate:[0,1,2].map(k=>r.reduce((s,x)=>s+x.phaseLate[k],0)/r.length)}]}))}));
 const contrasts={};for(const [a,b] of [["bai_full","quadratic"],["bai_full","raw"],["bai_near","raw"],["quadratic","random"],["raw","random"],["table","random"]]){const ds=[];for(let seed=7900;seed<7924;seed++){const q=rows.filter(r=>r.seed===seed&&r.task.endsWith("reversal"));ds.push(avg(q.filter(r=>r.arm===a),"post")-avg(q.filter(r=>r.arm===b),"post"))}const m=ds.reduce((s,x)=>s+x,0)/24,se=Math.sqrt(ds.reduce((s,x)=>s+(x-m)**2,0)/23/24);contrasts[a+"_vs_"+b]={mean:m,ci:[m-2.069*se,m+2.069*se],differences:ds}}
 return{rows,encoding,summary,contrasts}
}
console.log(JSON.stringify(life11(require('./bai_f65_core')),null,2));
