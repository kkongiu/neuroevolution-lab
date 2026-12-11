function life32(start=10000,end=10016){
 const arms=["random","sarsa0","sarsa04","sarsa08"],seqs={stable:[0,0,0],recurring:[0,1,0],novel:[0,1,2]},rows=[],mean=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const rng=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}};
 const dx=[1,0,-1,0],dy=[0,1,0,-1],gamma=.97,alpha=.18;
 for(let seed=start;seed<end;seed++){
  const rr=rng(Math.imul(seed,0x71a8b513)+971),gates=[1+rr()%3,5+rr()%3],goals=[16,34,52,70];
  for(let i=3;i>0;i--){let j=rr()%(i+1);[goals[i],goals[j]]=[goals[j],goals[i]]}
  for(const layout of ["open","detour"]){
   const next=new Int16Array(324);
   for(let p=0;p<81;p++)for(let a=0;a<4;a++){const x=p%9+dx[a],y=Math.floor(p/9)+dy[a];next[p*4+a]=x<0||x>=9||y<0||y>=9||(layout==="detour"&&x===4&&!gates.includes(y))?p:y*9+x}
   for(const [si,[sequence,contexts]] of Object.entries(seqs).entries()){
    const r=rng(Math.imul(seed,0x85ebca6b)+91+si*613),episodes=[];
    for(let phase=0;phase<3;phase++)for(let ep=0;ep<110;ep++){
     const x=1+r()%3,y=2+r()%5,goal=goals[contexts[phase]],draws=Array.from({length:61},()=>[r()/4294967296,r(),r()]);
     episodes.push({phase,ep,evaluation:ep>=90,start:y*9+x,goal,draws});
    }
    for(const arm of arms){
     const Q=new Float64Array(324),lambda=arm==="sarsa08"?.8:arm==="sarsa04"?.4:0,stat=Array.from({length:3},()=>({trainN:0,trainFood:0,trainSteps:0,trainCost:0,trainHits:0,trainReward:0,earlyFood:0,earlyN:0,testN:0,testFood:0,testSteps:0,testCost:0,testHits:0,testReward:0}));
     const choose=(p,e,t)=>{const [u,v,w]=e.draws[t];if(arm==="random"||(!e.evaluation&&u<.15))return v%4;let best=-Infinity,ties=[];for(let a=0;a<4;a++){const z=Q[p*4+a];if(z>best+1e-12){best=z;ties=[a]}else if(Math.abs(z-best)<=1e-12)ties.push(a)}return ties[w%ties.length]};
     for(const e of episodes){
      let p=e.start,a=choose(p,e,0),food=0,steps=0,hits=0,rewardSum=0;const trace=new Map();
      for(let t=0;t<60;t++){
       const i=p*4+a,n=next[i],hit=Number(n===p),success=Number(n===e.goal),terminal=success||t===59,reward=success-.01-.03*hit,b=terminal?0:choose(n,e,t+1);
       steps++;hits+=hit;rewardSum+=reward;
       if(!e.evaluation&&arm!=="random"){
        const delta=reward+(terminal?0:gamma*Q[n*4+b])-Q[i];
        if(lambda===0)Q[i]+=alpha*delta;
        else{trace.set(i,1);for(const [j,z] of trace){Q[j]+=alpha*delta*z;const d=z*gamma*lambda;if(d<1e-5)trace.delete(j);else trace.set(j,d)}}
       }
       if(success){food=1;break}if(terminal)break;p=n;a=b;
      }
      const s=stat[e.phase],cost=steps+.5*hits,prefix=e.evaluation?"test":"train";
      s[prefix+"N"]++;s[prefix+"Food"]+=food;s[prefix+"Steps"]+=steps;s[prefix+"Cost"]+=cost;s[prefix+"Hits"]+=hits;s[prefix+"Reward"]+=rewardSum;
      if(e.ep<30){s.earlyFood+=food;s.earlyN++}
     }
     if(!Q.every(Number.isFinite))throw Error("nonfinite Q");
     const phases=stat.map((s,phase)=>({phase,goal:goals[contexts[phase]],train:s.trainFood/s.trainN,test:s.testFood/s.testN,early:s.earlyFood/s.earlyN,trainMoves:s.trainSteps/s.trainN,testMoves:s.testSteps/s.testN,trainCollisions:s.trainHits/s.trainN,testCollisions:s.testHits/s.testN,trainEfficiency:s.trainFood/s.trainCost,testEfficiency:s.testFood/s.testCost,trainReward:s.trainReward/s.trainN,testReward:s.testReward/s.testN,...s}));
     const sum=k=>stat.reduce((s,v)=>s+v[k],0);
     rows.push({seed,layout,sequence,arm,gates,goals:contexts.map(i=>goals[i]),n:episodes.length,train:sum("trainFood")/sum("trainN"),test:sum("testFood")/sum("testN"),trainEfficiency:sum("trainFood")/sum("trainCost"),testEfficiency:sum("testFood")/sum("testCost"),trainMoves:sum("trainSteps")/sum("trainN"),testMoves:sum("testSteps")/sum("testN"),trainCollisions:sum("trainHits")/sum("trainN"),testCollisions:sum("testHits")/sum("testN"),trainReward:sum("trainReward")/sum("trainN"),testReward:sum("testReward")/sum("testN"),returnEarly:sequence==="recurring"?phases[2].early:null,phases})
    }
   }
  }
 }
 return rows
}
function aggregate32(rows){
 if(rows.length!==384||new Set(rows.map(r=>[r.seed,r.layout,r.sequence,r.arm].join("/"))).size!==384)throw Error("row count/duplicates");
 const arms=["random","sarsa0","sarsa04","sarsa08"],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length,summary={},contrasts={};
 for(const layout of ["open","detour"])for(const sequence of ["stable","recurring","novel","all"])for(const arm of arms){
  const q=rows.filter(r=>r.layout===layout&&(sequence==="all"||r.sequence===sequence)&&r.arm===arm);
  summary[[layout,sequence,arm].join("/")]=Object.fromEntries(["train","test","trainEfficiency","testEfficiency","trainMoves","testMoves","trainCollisions","testCollisions","trainReward","testReward","returnEarly"].map(k=>[k,k==="returnEarly"&&sequence!=="recurring"?null:avg(q,k)]))
 }
 for(const [layout,sequence,key] of [["detour","all","train"],["detour","all","trainEfficiency"],["detour","recurring","returnEarly"],["open","all","test"],["detour","novel","test"],["detour","all","test"]])for(const b of ["sarsa0","sarsa04","random"]){
  const differences=[];for(let seed=10000;seed<10016;seed++){const q=rows.filter(r=>r.seed===seed&&r.layout===layout&&(sequence==="all"||r.sequence===sequence));differences.push(avg(q.filter(r=>r.arm==="sarsa08"),key)-avg(q.filter(r=>r.arm===b),key))}
  const mean=differences.reduce((a,x)=>a+x,0)/16,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/15/16);contrasts[[layout,sequence,key,b].join("/")]={mean,ci:[mean-2.131*se,mean+2.131*se],differences}
 }
 const gate={};for(const [layout,sequence,key,threshold] of [["detour","all","train",0],["detour","all","trainEfficiency",0],["detour","recurring","returnEarly",0],["open","all","test",-.03],["detour","novel","test",-.03]]){const k=[layout,sequence,key,"sarsa0"].join("/");gate[k]=contrasts[k].ci[0]>threshold}gate.detourAbsolute=summary["detour/all/sarsa08"].test>=.70;
 return{episodes:rows.reduce((s,r)=>s+r.n,0),summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
const rows=life32(); console.log(JSON.stringify({rows,...aggregate32(rows)}));
