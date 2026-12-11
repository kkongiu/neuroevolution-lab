function life35(start=10300,end=10316){
 const arms=["landmark_filter","landmark_archive","failure_archive","validity_archive","validity_sham"],seqs={stable:[0,0,0],recurring:[0,1,0],novel:[0,1,2]},rows=[];
 const rng=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}};
 const dx=[1,0,-1,0],dy=[0,1,0,-1],gamma=.97,alpha=.18,lambda=.8;
 const drift=(p,a)=>Math.max(0,Math.min(8,Math.floor(p/9)+dy[a]))*9+Math.max(0,Math.min(8,p%9+dx[a]));
 const trueBin=(p,k)=>Math.floor((Math.abs(p%9-(k?8:0))+Math.floor(p/9))/3);
 const noisy=(b,u)=>Math.max(0,Math.min(5,b+(u<.05?-1:u>=.95?1:0)));
 const lik=(b,o)=>.9*Number(b===o)+.05*Number(Math.max(0,b-1)===o)+.05*Number(Math.min(5,b+1)===o);
 const observations=Array.from({length:36},(_,o)=>Float64Array.from({length:81},(_,p)=>lik(trueBin(p,0),Math.floor(o/6))*lik(trueBin(p,1),o%6)));
 const moves=Array.from({length:4},(_,a)=>Array.from({length:81},(_,p)=>[a,(a+1)%4,(a+3)%4].map((b,j)=>[drift(p,b),j?.05:.9])));
 const hitLikelihood=Array.from({length:4},(_,a)=>Float64Array.from({length:81},(_,p)=>moves[a][p].reduce((s,[q,w])=>s+w*(q===p?1:.1),0)));
 for(let seed=start;seed<end;seed++){
  const rr=rng(Math.imul(seed,0x71a8b513)+971),pairs=Array.from({length:9},(_,i)=>[1+i%3,5+Math.floor(i/3)]),goals=[16,34,52,70];
  for(const list of [pairs,goals])for(let i=list.length-1;i>0;i--){let j=rr()%(i+1);[list[i],list[j]]=[list[j],list[i]]}
  const transitions=pairs.slice(0,3).map(gates=>Int16Array.from({length:324},(_,i)=>{const p=i>>2,a=i%4,x=p%9+dx[a],y=Math.floor(p/9)+dy[a];return x<0||x>=9||y<0||y>=9||(x===4&&!gates.includes(y))?p:y*9+x}));
  for(const [si,[sequence,contexts]] of Object.entries(seqs).entries())for(const change of (sequence==="stable"?["none"]:["food","wall","both"])){
   const r=rng(Math.imul(seed,0x85ebca6b)+91+si*613),episodes=[];
   for(let phase=0;phase<3;phase++)for(let ep=0;ep<110;ep++){
    const x=1+r()%3,y=2+r()%5,goal=goals[change==="wall"?0:contexts[phase]],draws=Array.from({length:61},()=>[r()/4294967296,r(),r(),r()/4294967296,r()/4294967296,r()/4294967296]);
    episodes.push({phase,ep,evaluation:ep>=90,start:y*9+x,goal,draws});
   }
   const interval=0;for(const arm of arms){
    const Q=new Float64Array(324),archive=new Map(),recency=new Map(),validity=new Map(),history=[],sh=rng(Math.imul(seed,0xabcdef01)+si*31+41+interval),hasArchive=arm!=="landmark_filter",adaptive=arm.startsWith("validity"),automatic=arm==="landmark_archive",filter=true,landmark=true;
    let lastSuccess=null,clock=0,admissions=0,replacements=0,evictions=0,resets=0,scoreRejections=0,scoreFailures=0,scoreSuccesses=0;
    const stat=Array.from({length:3},()=>({trainN:0,trainFood:0,trainSteps:0,trainCost:0,trainHits:0,trainReward:0,trainCorrectPos:0,trainError:0,trainArchive:0,trainTerminalCorrect:0,trainSwitches:0,earlyFood:0,earlyN:0,testN:0,testFood:0,testSteps:0,testCost:0,testHits:0,testReward:0,testCorrectPos:0,testError:0,testArchive:0,testTerminalCorrect:0,testSwitches:0,admissions:0,replacements:0,evictions:0,resets:0}));
    const prob=new Float64Array(81),tmp=new Float64Array(81);
    for(const e of episodes){
     if(adaptive&&!e.evaluation)for(const [k,v] of validity)validity.set(k,.5+.95*(v-.5));
     const s=stat[e.phase],next=transitions[change==="food"?0:contexts[e.phase]];let p=e.start,est=p,food=0,steps=0,hits=0,rewardSum=0,correctPos=0,error=0,archiveMoves=0,switches=0,head=automatic&&archive.has(lastSuccess)?lastSuccess:"current",headSteps=0,exhausted=false,terminalCorrect=0;
     const trace=new Map(),tried=new Set();prob.fill(0);prob[p]=1;
     const choose=(q,t)=>{const [u,v,w]=e.draws[t];if(!e.evaluation&&u<.15)return v%4;const table=head==="current"?Q:archive.get(head);let best=-Infinity,ties=[];for(let a=0;a<4;a++){const z=table[q*4+a];if(z>best+1e-12){best=z;ties=[a]}else if(Math.abs(z-best)<=1e-12)ties.push(a)}return ties[w%ties.length]};
     function maybeSwitch(){
      if(!hasArchive||!archive.size||exhausted)return;
      const target=head==="current"?lastSuccess:head;
      if(headSteps<15&&(target===null||est!==target))return;
      if(adaptive&&!e.evaluation&&head!=="current"){validity.set(head,.8*validity.get(head));scoreFailures++}
      tried.add(head);const candidates=Array.from(archive.keys()).filter(k=>{if(tried.has(k))return false;if(adaptive&&validity.get(k)<.35){scoreRejections++;return false}return true}).sort((a,b)=>(adaptive?validity.get(b)-validity.get(a):0)||(recency.get(b)??-1)-(recency.get(a)??-1)||a-b);
      const old=head;head=candidates.length?candidates[0]:"current";headSteps=0;if(!candidates.length)exhausted=true;if(old!==head)switches++;
     }
     let a=choose(est,0);
     for(let t=0;t<60;t++){
      const i=est*4+a,slip=e.draws[t][3],actual=slip<.9?a:slip<.95?(a+1)%4:(a+3)%4,n=next[p*4+actual],hit=Number(n===p),success=Number(n===e.goal),terminal=success||t===59,reward=success-.01-.03*hit;
      steps++;hits+=hit;rewardSum+=reward;correctPos+=Number(est===p);error+=Math.abs(est%9-p%9)+Math.abs(Math.floor(est/9)-Math.floor(p/9));archiveMoves+=Number(head!=="current");headSteps++;
      if(interval&&(t+1)%interval===0){est=n;prob.fill(0);prob[n]=1}
      else if(!filter){if(!hit)est=drift(est,a)}
      else{
       tmp.fill(0);
       if(hit){const h=hitLikelihood[a];for(let q=0;q<81;q++)tmp[q]=prob[q]*h[q]}
       else{const m=moves[a];for(let q=0;q<81;q++){const v=prob[q];if(v===0)continue;for(const [dest,w] of m[q])if(dest!==q)tmp[dest]+=.9*w*v}}
       const o=noisy(trueBin(n,0),e.draws[t][4])*6+noisy(trueBin(n,1),e.draws[t][5]),l=observations[o];let total=0,best=-1,idx=0;
       for(let q=0;q<81;q++){if(landmark)tmp[q]*=l[q];total+=tmp[q];if(tmp[q]>best){best=tmp[q];idx=q}}
       if(total<=0){resets++;s.resets++;total=0;best=-1;for(let q=0;q<81;q++){tmp[q]=landmark?l[q]:1;total+=tmp[q];if(tmp[q]>best){best=tmp[q];idx=q}}}
       if(!(total>0))throw Error("impossible posterior");for(let q=0;q<81;q++)prob[q]=tmp[q]/total;est=idx;
      }
      if(!terminal)maybeSwitch();const b=terminal?0:choose(est,t+1);
      if(!e.evaluation){const delta=reward+(terminal?0:gamma*Q[est*4+b])-Q[i];trace.set(i,1);for(const [j,z] of trace){Q[j]+=alpha*delta*z;const d=z*gamma*lambda;if(d<1e-5)trace.delete(j);else trace.set(j,d)}}
      if(terminal&&adaptive&&!e.evaluation&&head!=="current"){validity.set(head,.8*validity.get(head)+.2*success);if(success)scoreSuccesses++;else scoreFailures++}
      if(success){food=1;terminalCorrect=Number(est===n);break}if(terminal)break;p=n;a=b;
     }
     const cost=steps+.5*hits,prefix=e.evaluation?"test":"train";
     for(const [k,v] of Object.entries({N:1,Food:food,Steps:steps,Cost:cost,Hits:hits,Reward:rewardSum,CorrectPos:correctPos,Error:error,Archive:archiveMoves,TerminalCorrect:terminalCorrect,Switches:switches}))s[prefix+k]+=v;
     if(e.ep<30){s.earlyFood+=food;s.earlyN++}
     if(!e.evaluation&&hasArchive){
      clock++;history.push(food?est:null);if(history.length>10)history.shift();
      if(food){lastSuccess=est;recency.set(est,clock);
       if(history.filter(k=>k===est).length>=7){
        const copy=Q.slice();if(arm==="validity_sham")for(let j=80;j>0;j--){const k=sh()%(j+1);for(let z=0;z<4;z++){const u=j*4+z,v=k*4+z;[copy[u],copy[v]]=[copy[v],copy[u]]}}
        if(archive.has(est)){replacements++;s.replacements++}
        else{if(archive.size===3){const k=archive.keys().next().value;archive.delete(k);validity.delete(k);evictions++;s.evictions++}admissions++;s.admissions++;if(adaptive)validity.set(est,.5)}archive.set(est,copy);
       }
      }
     }
    }
    if(!Q.every(Number.isFinite)||archive.size>3)throw Error("Q/archive invariant");
    const sum=k=>stat.reduce((s,v)=>s+v[k],0),metrics=(f)=>({train:f("trainFood")/f("trainN"),test:f("testFood")/f("testN"),trainEfficiency:f("trainFood")/f("trainCost"),testEfficiency:f("testFood")/f("testCost"),trainMoves:f("trainSteps")/f("trainN"),testMoves:f("testSteps")/f("testN"),trainLocalization:f("trainCorrectPos")/f("trainSteps"),testLocalization:f("testCorrectPos")/f("testSteps"),trainError:f("trainError")/f("trainSteps"),testError:f("testError")/f("testSteps"),trainTerminalCorrect:f("trainTerminalCorrect")/Math.max(1,f("trainFood")),testTerminalCorrect:f("testTerminalCorrect")/Math.max(1,f("testFood")),trainArchiveFraction:f("trainArchive")/f("trainSteps"),testArchiveFraction:f("testArchive")/f("testSteps"),trainCollisions:f("trainHits")/f("trainN"),testCollisions:f("testHits")/f("testN"),trainReward:f("trainReward")/f("trainN"),testReward:f("testReward")/f("testN")});
    const phases=stat.map((s,phase)=>({...s,...metrics(k=>s[k]),trainRewardTotal:s.trainReward,testRewardTotal:s.testReward,phase,goal:goals[change==="wall"?0:contexts[phase]],gates:pairs[change==="food"?0:contexts[phase]],early:s.earlyFood/s.earlyN}));
    rows.push({seed,sequence,change,interval,arm,n:episodes.length,...metrics(sum),returnEarly:sequence==="recurring"?phases[2].early:null,admissions,replacements,evictions,resets,scoreRejections,scoreFailures,scoreSuccesses,validityMean:validity.size?Array.from(validity.values()).reduce((a,b)=>a+b,0)/validity.size:null,phases});
   }
  }
 }
 return rows
}

function aggregate35(rows){
 if(rows.length!==560||new Set(rows.map(r=>[r.seed,r.sequence,r.change,r.arm].join("/"))).size!==560)throw Error("rows");
 const arms=["landmark_filter","landmark_archive","failure_archive","validity_archive","validity_sham"],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length,summary={},contrasts={},gate={};
 const keys=["train","test","trainEfficiency","testEfficiency","trainMoves","testMoves","trainLocalization","testLocalization","trainTerminalCorrect","trainArchiveFraction","testArchiveFraction","returnEarly","admissions","replacements","evictions","scoreRejections","scoreFailures","scoreSuccesses"];
 for(const change of ["none","food","wall","both","all"])for(const seq of ["stable","recurring","novel","all"])for(const arm of arms){
  const q=rows.filter(r=>(change==="all"||r.change===change)&&(seq==="all"||r.sequence===seq)&&r.arm===arm);
  if(!q.length)continue;
  summary[[change,seq,arm].join("/")]=Object.fromEntries(keys.map(k=>[k,k==="returnEarly"&&seq!=="recurring"?null:avg(q,k)]))
 }
 const comparisons=[
 ["all","recurring","returnEarly","validity_archive","landmark_filter",0],["all","recurring","returnEarly","validity_archive","validity_sham",0],["all","novel","train","validity_archive","landmark_filter",-.03],["all","novel","trainEfficiency","validity_archive","landmark_filter",-.005],["all","all","test","validity_archive","landmark_filter",-.03],["all","novel","train","validity_archive","landmark_archive",0],["all","recurring","returnEarly","validity_archive","landmark_archive",-.05],
 ...["all","food","wall","both"].flatMap(c=>[["recurring","returnEarly"],["novel","train"],["novel","trainEfficiency"],["all","test"]].flatMap(([seq,key])=>[["validity_archive","failure_archive"],["failure_archive","landmark_archive"],["validity_archive","landmark_filter"],["landmark_archive","landmark_filter"]].map(([a,b])=>[c,seq,key,a,b,null])))
 ];
 for(const [change,seq,key,a,b,threshold] of comparisons){
  const ds=[];for(let seed=10300;seed<10316;seed++){const q=rows.filter(r=>r.seed===seed&&(change==="all"||r.change===change)&&(seq==="all"||r.sequence===seq));ds.push(avg(q.filter(r=>r.arm===a),key)-avg(q.filter(r=>r.arm===b),key))}
  const mean=ds.reduce((s,v)=>s+v,0)/16,se=Math.sqrt(ds.reduce((s,v)=>s+(v-mean)**2,0)/15/16),k=[change,seq,key,a,b].join("/");
  contrasts[k]={mean,ci:[mean-2.131*se,mean+2.131*se],differences:ds};if(threshold!==null)gate[k]=contrasts[k].ci[0]>threshold
 }
 return{episodes:rows.reduce((s,r)=>s+r.n,0),moves:rows.reduce((s,r)=>s+r.phases.reduce((v,p)=>v+p.trainSteps+p.testSteps,0),0),summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
const rows=life35(); console.log(JSON.stringify({rows,...aggregate35(rows)}));
