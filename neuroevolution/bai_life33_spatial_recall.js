function life33(start=10100,end=10124){
 const arms=["exact","stale","integrated","integrated_archive","integrated_sham"],seqs={stable:[0,0,0],recurring:[0,1,0],novel:[0,1,2]},rows=[];
 const rng=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}};
 const dx=[1,0,-1,0],dy=[0,1,0,-1],gamma=.97,alpha=.18,lambda=.8;
 const drift=(p,a)=>Math.max(0,Math.min(8,Math.floor(p/9)+dy[a]))*9+Math.max(0,Math.min(8,p%9+dx[a]));
 for(let seed=start;seed<end;seed++){
  const rr=rng(Math.imul(seed,0x71a8b513)+971),gates=[1+rr()%3,5+rr()%3],goals=[16,34,52,70];
  for(let i=3;i>0;i--){let j=rr()%(i+1);[goals[i],goals[j]]=[goals[j],goals[i]]}
  for(const layout of ["open","detour"]){
   const next=new Int16Array(324);
   for(let p=0;p<81;p++)for(let a=0;a<4;a++){const x=p%9+dx[a],y=Math.floor(p/9)+dy[a];next[p*4+a]=x<0||x>=9||y<0||y>=9||(layout==="detour"&&x===4&&!gates.includes(y))?p:y*9+x}
   for(const [si,[sequence,contexts]] of Object.entries(seqs).entries()){
    const r=rng(Math.imul(seed,0x85ebca6b)+91+si*613),episodes=[];
    for(let phase=0;phase<3;phase++)for(let ep=0;ep<110;ep++){
     const x=1+r()%3,y=2+r()%5,goal=goals[contexts[phase]],draws=Array.from({length:61},()=>[r()/4294967296,r(),r(),r()/4294967296]);
     episodes.push({phase,ep,evaluation:ep>=90,start:y*9+x,goal,draws});
    }
    for(const arm of arms){
     const Q=new Float64Array(324),archive=new Map(),recency=new Map(),successHistory=[],sh=rng(Math.imul(seed,0xabcdef01)+si*31+41+(layout==="detour"?61:0)),hasArchive=arm.endsWith("_archive")||arm.endsWith("_sham");
     let lastSuccess=null,clock=0,admissions=0,replacements=0,evictions=0;
     const stat=Array.from({length:3},()=>({trainN:0,trainFood:0,trainSteps:0,trainCost:0,trainHits:0,trainReward:0,trainCorrectPos:0,trainArchive:0,trainSwitches:0,earlyFood:0,earlyN:0,testN:0,testFood:0,testSteps:0,testCost:0,testHits:0,testReward:0,testCorrectPos:0,testArchive:0,testSwitches:0,admissions:0,replacements:0,evictions:0}));
     for(const e of episodes){
      let p=e.start,est=p,food=0,steps=0,hits=0,rewardSum=0,correctPos=0,archiveMoves=0,switches=0,head=hasArchive&&archive.has(lastSuccess)?lastSuccess:"current",headSteps=0,exhausted=false;
      const trace=new Map(),tried=new Set();
      const choose=(q,t)=>{const [u,v,w]=e.draws[t];if(!e.evaluation&&u<.15)return v%4;const table=head==="current"?Q:archive.get(head);let best=-Infinity,ties=[];for(let a=0;a<4;a++){const z=table[q*4+a];if(z>best+1e-12){best=z;ties=[a]}else if(Math.abs(z-best)<=1e-12)ties.push(a)}return ties[w%ties.length]};
      function maybeSwitch(){
       if(!hasArchive||!archive.size||exhausted)return;
       const target=head==="current"?lastSuccess:head;
       if(headSteps<15&&(target===null||est!==target))return;
       tried.add(head);
       const candidates=Array.from(archive.keys()).filter(k=>!tried.has(k)).sort((a,b)=>(recency.get(b)??-1)-(recency.get(a)??-1)||a-b);
       const old=head;head=candidates.length?candidates[0]:"current";headSteps=0;if(!candidates.length)exhausted=true;if(old!==head)switches++;
      }
      let a=choose(est,0);
      for(let t=0;t<60;t++){
       const i=est*4+a,slip=e.draws[t][3],actual=slip<.9?a:slip<.95?(a+1)%4:(a+3)%4,n=next[p*4+actual],hit=Number(n===p),success=Number(n===e.goal),terminal=success||t===59,reward=success-.01-.03*hit;
       steps++;hits+=hit;rewardSum+=reward;correctPos+=Number(est===p);archiveMoves+=Number(head!=="current");headSteps++;
       if(arm==="exact"||(t+1)%5===0||success)est=n;
       else if(arm!=="stale"&&!hit)est=drift(est,a);
       if(!terminal)maybeSwitch();
       const b=terminal?0:choose(est,t+1);
       if(!e.evaluation){
        const delta=reward+(terminal?0:gamma*Q[est*4+b])-Q[i];
        trace.set(i,1);for(const [j,z] of trace){Q[j]+=alpha*delta*z;const d=z*gamma*lambda;if(d<1e-5)trace.delete(j);else trace.set(j,d)}
       }
       if(success){food=1;break}if(terminal)break;p=n;a=b;
      }
      const s=stat[e.phase],cost=steps+.5*hits,prefix=e.evaluation?"test":"train";
      s[prefix+"N"]++;s[prefix+"Food"]+=food;s[prefix+"Steps"]+=steps;s[prefix+"Cost"]+=cost;s[prefix+"Hits"]+=hits;s[prefix+"Reward"]+=rewardSum;s[prefix+"CorrectPos"]+=correctPos;s[prefix+"Archive"]+=archiveMoves;s[prefix+"Switches"]+=switches;
      if(e.ep<30){s.earlyFood+=food;s.earlyN++}
      if(!e.evaluation&&hasArchive){
       clock++;successHistory.push(food?est:null);if(successHistory.length>10)successHistory.shift();
       if(food){
        lastSuccess=est;recency.set(est,clock);
        if(successHistory.filter(k=>k===est).length>=7){
         const copy=Q.slice();
         if(arm==="integrated_sham"){for(let j=80;j>0;j--){const k=sh()%(j+1);for(let z=0;z<4;z++){const u=j*4+z,v=k*4+z;[copy[u],copy[v]]=[copy[v],copy[u]]}}}
         if(archive.has(est)){replacements++;s.replacements++}
         else {if(archive.size===3){archive.delete(archive.keys().next().value);evictions++;s.evictions++}admissions++;s.admissions++}
         archive.set(est,copy);
        }
       }
      }
     }
     if(!Q.every(Number.isFinite)||archive.size>3)throw Error("Q/archive invariant");
     const phases=stat.map((s,phase)=>({phase,goal:goals[contexts[phase]],train:s.trainFood/s.trainN,test:s.testFood/s.testN,early:s.earlyFood/s.earlyN,trainMoves:s.trainSteps/s.trainN,testMoves:s.testSteps/s.testN,trainCollisions:s.trainHits/s.trainN,testCollisions:s.testHits/s.testN,trainEfficiency:s.trainFood/s.trainCost,testEfficiency:s.testFood/s.testCost,trainRewardMean:s.trainReward/s.trainN,testRewardMean:s.testReward/s.testN,trainLocalization:s.trainCorrectPos/s.trainSteps,testLocalization:s.testCorrectPos/s.testSteps,trainArchiveFraction:s.trainArchive/s.trainSteps,testArchiveFraction:s.testArchive/s.testSteps,...s}));
     const sum=k=>stat.reduce((s,v)=>s+v[k],0);
     rows.push({seed,layout,sequence,arm,gates,goals:contexts.map(i=>goals[i]),n:episodes.length,train:sum("trainFood")/sum("trainN"),test:sum("testFood")/sum("testN"),trainEfficiency:sum("trainFood")/sum("trainCost"),testEfficiency:sum("testFood")/sum("testCost"),trainMoves:sum("trainSteps")/sum("trainN"),testMoves:sum("testSteps")/sum("testN"),trainCollisions:sum("trainHits")/sum("trainN"),testCollisions:sum("testHits")/sum("testN"),trainReward:sum("trainReward")/sum("trainN"),testReward:sum("testReward")/sum("testN"),trainLocalization:sum("trainCorrectPos")/sum("trainSteps"),testLocalization:sum("testCorrectPos")/sum("testSteps"),trainArchiveFraction:sum("trainArchive")/sum("trainSteps"),testArchiveFraction:sum("testArchive")/sum("testSteps"),returnEarly:sequence==="recurring"?phases[2].early:null,admissions,replacements,evictions,phases})
    }
   }
  }
 }
 return rows
}
function aggregate33(rows){
 if(rows.length!==720||new Set(rows.map(r=>[r.seed,r.layout,r.sequence,r.arm].join("/"))).size!==720)throw Error("row count/duplicates");
 const arms=["exact","stale","integrated","integrated_archive","integrated_sham"],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length,summary={},contrasts={};
 for(const layout of ["open","detour"])for(const sequence of ["stable","recurring","novel","all"])for(const arm of arms){
  const q=rows.filter(r=>r.layout===layout&&(sequence==="all"||r.sequence===sequence)&&r.arm===arm);
  summary[[layout,sequence,arm].join("/")]=Object.fromEntries(["train","test","trainEfficiency","testEfficiency","trainMoves","testMoves","trainCollisions","testCollisions","trainReward","testReward","trainLocalization","testLocalization","trainArchiveFraction","testArchiveFraction","returnEarly","admissions","replacements","evictions"].map(k=>[k,k==="returnEarly"&&sequence!=="recurring"?null:avg(q,k)]))
 }
 const comparisons=[
 ["detour","all","test","integrated","stale",0],["detour","all","train","integrated","stale",0],["detour","all","testEfficiency","integrated","stale",0],["detour","all","test","integrated","exact",-.05],
 ["detour","recurring","returnEarly","integrated_archive","integrated",0],["detour","recurring","returnEarly","integrated_archive","integrated_sham",0],["detour","novel","train","integrated_archive","integrated",-.03],["detour","stable","test","integrated_archive","integrated",-.03],["detour","recurring","test","integrated_archive","integrated",-.03],["detour","all","trainEfficiency","integrated_archive","integrated",-.005],
 ["detour","all","testLocalization","integrated","stale",null],["detour","all","test","integrated_archive","integrated",null],["open","all","test","integrated","exact",null],["detour","novel","test","integrated_archive","integrated",null],["detour","all","train","integrated_archive","integrated_sham",null],["detour","all","test","integrated_archive","integrated_sham",null]
 ];
 const pathGate={},archiveGate={};
 for(let index=0;index<comparisons.length;index++){
  const [layout,sequence,key,a,b,threshold]=comparisons[index],differences=[];
  for(let seed=10100;seed<10124;seed++){const q=rows.filter(r=>r.seed===seed&&r.layout===layout&&(sequence==="all"||r.sequence===sequence));differences.push(avg(q.filter(r=>r.arm===a),key)-avg(q.filter(r=>r.arm===b),key))}
  const mean=differences.reduce((a,x)=>a+x,0)/24,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/23/24),k=[layout,sequence,key,a,b].join("/");
  contrasts[k]={mean,ci:[mean-2.069*se,mean+2.069*se],differences};if(threshold!==null)(index<4?pathGate:archiveGate)[k]=contrasts[k].ci[0]>threshold
 }
 return{episodes:rows.reduce((s,r)=>s+r.n,0),moves:rows.reduce((s,r)=>s+r.phases.reduce((v,p)=>v+p.trainSteps+p.testSteps,0),0),summary,contrasts,pathGate,archiveGate,pathPromote:Object.values(pathGate).every(Boolean),archivePromote:Object.values(archiveGate).every(Boolean)}
}
const rows=life33(); console.log(JSON.stringify({rows,...aggregate33(rows)}));
