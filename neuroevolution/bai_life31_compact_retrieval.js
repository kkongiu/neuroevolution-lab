function life31(){
 const arms=["single","archive_hard","compact_single","compact_hard","compact_bayes","compact_sham"],seqs={stable:[0,0,0,0,0,0],recurring:[0,1,0,2,1,0],novel:[0,1,2,3,4,5],mixed:[0,1,0,2,3,1]},D=137,scale=1/Math.sqrt(D),rows=[],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
 const active=[0,...[0,1,2,3,8,9,10,11].map(i=>1+i)];for(let i=0,j=17;i<16;i++)for(let k=i+1;k<16;k++,j++)if([0,1,2,3,8,9,10,11].includes(i)&&k===i+4)active.push(j);if(active.length!==17)throw Error("compact dimensions");
 const rng=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}},clip=x=>Math.max(-1,Math.min(1,x)),pred=(w,f)=>{let p=0;for(let j=0;j<D;j++)p+=w[j]*f[j];return clip(p)},dist=(w,v)=>Math.sqrt(w.reduce((s,x,j)=>s+(x-v[j])**2,0));
 for(let seed=9900;seed<9916;seed++)for(const task of ["last","pair"]){
  const rr=rng(Math.imul(seed,0x71a8b513)+971),rules=Array.from({length:8},(_,i)=>i);
  for(let i=7;i>0;i--){let j=rr()%(i+1);[rules[i],rules[j]]=[rules[j],rules[i]]}
  for(const [si,[sequence,contexts]] of Object.entries(seqs).entries()){
   const r=rng(Math.imul(seed,0x85ebca6b)+91+si*613),br=rng(Math.imul(seed,0x9e3779b9)+si*731),episodes=[];
   for(let block=0;block<6;block++){
    const len=240+br()%121,rule=rules[contexts[block]],bank=rule>>2,bit=rule%4,returning=block>0&&contexts[block-1]!==contexts[block]&&contexts.slice(0,block-1).includes(contexts[block]);
    for(let offset=0;offset<len;offset++){
     // Direct construction of balanced final registers via explicit event routing.
     const n=6+r()%7,pos=Array.from({length:n-1},(_,i)=>i);
     for(let i=0;i<4;i++){let j=i+r()%(pos.length-i);[pos[i],pos[j]]=[pos[j],pos[i]]}
     const mem=new Float64Array(16);
     for(let k=0;k<n;k++){const x=Array.from({length:4},()=>r()&1?1:-1);r();const j=pos.slice(0,4).indexOf(k);if(j<0)continue;const off=(j>>1)*8;for(let i=0;i<4;i++){mem[off+i+4]=mem[off+i];mem[off+i]=x[i]}}
     const target=task==="last"?mem[8*bank+bit]:mem[8*bank+bit]*mem[8*bank+4+bit],f=new Float64Array(D);f[0]=scale;for(let i=0;i<16;i++)f[1+i]=mem[i]*scale;for(let i=0,j=17;i<16;i++)for(let k=i+1;k<16;k++,j++)f[j]=mem[i]*mem[k]*scale;
     const noise=r()/4294967296<.85?1:-1,tie=r()&1?1:-1;
     for(let k=0;k<4;k++)for(let j=0;j<5;j++)r(); // irrelevant feedback-delay inputs, working features saved
     episodes.push({block,offset,returning,context:contexts[block],f,target,noise,tie});
    }
   }
   for(const arm of arms){
    const compact=arm.startsWith("compact_"),policy=compact?arm.replace("compact_","archive_").replace("archive_single","single"):arm;
    const w=new Float64Array(D),archive=[],scores=[1],post=[1],sh=rng(Math.imul(seed,0xabcdef01)+si*31+41),blocks=Array.from({length:6},()=>({n:0,correct:0,reward:0,early:0,earlyN:0,archiveMass:0,wrongArchive:0,archiveChosen:0}));let admissions=0,evictions=0,duplicates=0;
    for(let t=0;t<episodes.length;t++){
     const e=episodes[t],s=blocks[e.block],f=compact?Float64Array.from(e.f,(v,j)=>active.includes(j)?v*Math.sqrt(137/17):0):e.f,p=[pred(w,f),...archive.map(h=>pred(h.w,f))],K=p.length;let mass=[1,...archive.map(()=>0)],mix=post.map(q=>.98*q+.02/K);
     if(policy==="archive_hard"||policy==="archive_sham"){let j=0;for(let k=1;k<K;k++)if(scores[k]<scores[j])j=k;if(j>0&&scores[j]<scores[0]-.05){mass.fill(0);mass[j]=1}}
     else if(policy==="archive_soft"){let low=Math.min(...scores),z=scores.map(v=>Math.exp(-8*(v-low))),sum=z.reduce((a,b)=>a+b,0);mass=z.map(v=>v/sum)}
     else if(policy==="archive_bayes")mass=mix;
     const v=p.reduce((a,x,j)=>a+x*mass[j],0),a=Math.abs(v)<1e-12?e.tie:Math.sign(v),correct=Number(a===e.target),reward=(correct?1:-1)*e.noise,y=a*reward;
     s.n++;s.correct+=correct;s.reward+=reward;s.archiveMass+=1-mass[0];if(e.offset<50){s.early+=correct;s.earlyN++}
     let choice=mass.indexOf(Math.max(...mass));if(choice>0){s.archiveChosen++;s.wrongArchive+=Number(archive[choice-1].context!==e.context)}
     for(let j=0;j<K;j++)scores[j]=.95*scores[j]+.05*(y-p[j])**2;
     const u=mix.map((q,j)=>q*Math.max(.05,Math.min(.95,(1+y*p[j])/2))),sum=u.reduce((a,b)=>a+b,0);for(let j=0;j<K;j++)post[j]=u[j]/sum;
     for(let j=0;j<D;j++)w[j]+=.5*(y-p[0])*f[j];
     if(policy==="single"||(t+1)%60!==0||scores[0]>=.68)continue;
     // Store original snapshot separately for identical admission in sham control.
     if(archive.some(h=>dist(w,h.original)<=.5)){duplicates++;continue}
     if(archive.length===3){archive.shift();scores.splice(1,1);post.splice(1,1);evictions++}
     const copy=w.slice(),stored=copy.slice();if(policy==="archive_sham"){const ids=compact?active:Array.from({length:D},(_,i)=>i);for(let j=ids.length-1;j>0;j--){let k=sh()%(j+1),u=ids[j],v=ids[k];[stored[u],stored[v]]=[stored[v],stored[u]]}}
     archive.push({w:stored,original:copy,context:e.context});scores.push(policy==="archive_sham"?1:scores[0]);const total=post.reduce((a,b)=>a+b,0);for(let j=0;j<post.length;j++)post[j]=.9*post[j]/total;post.push(.1);admissions++;
    }
    const n=episodes.length,returns=blocks.filter((_,b)=>episodes.find(e=>e.block===b).returning),total=k=>blocks.reduce((a,s)=>a+s[k],0);
    rows.push({seed,task,sequence,arm,n,accuracy:total("correct")/n,reward:total("reward")/n,returnEarly:returns.length?returns.reduce((a,s)=>a+s.early,0)/returns.reduce((a,s)=>a+s.earlyN,0):null,archiveMass:total("archiveMass")/n,wrongRecall:total("wrongArchive")/Math.max(1,total("archiveChosen")),archiveChosen:total("archiveChosen"),admissions,evictions,duplicates,blocks:blocks.map((s,b)=>({context:contexts[b],n:s.n,accuracy:s.correct/s.n,reward:s.reward/s.n,early:s.early/s.earlyN,archiveMass:s.archiveMass/s.n,wrongRecall:s.wrongArchive/Math.max(1,s.archiveChosen),archiveChosen:s.archiveChosen}))})
   }
  }
 }
 if(rows.length!==768)throw Error("rows");
 const summary={};for(const sequence of Object.keys(seqs))for(const arm of arms){const q=rows.filter(r=>r.sequence===sequence&&r.arm===arm);summary[sequence+"/"+arm]=Object.fromEntries(["accuracy","reward","returnEarly","archiveMass","wrongRecall","archiveChosen","admissions"].map(k=>[k,q[0][k]===null?null:avg(q,k)]))}
 const contrasts={};for(const [seq,key,a,b] of [...[["recurring","returnEarly"],["mixed","returnEarly"],["novel","accuracy"],["stable","accuracy"],["mixed","accuracy"],["recurring","accuracy"]].flatMap(([seq,key])=>["compact_single","compact_sham","compact_bayes","archive_hard"].map(b=>[seq,key,"compact_hard",b])),["novel","accuracy","compact_single","single"],["recurring","accuracy","compact_single","single"],["recurring","admissions","compact_hard","archive_hard"]]){
  const differences=[];for(let seed=9900;seed<9916;seed++){const q=rows.filter(r=>r.seed===seed&&r.sequence===seq);differences.push(avg(q.filter(r=>r.arm===a),key)-avg(q.filter(r=>r.arm===b),key))}
  const mean=differences.reduce((a,x)=>a+x,0)/16,se=Math.sqrt(differences.reduce((a,x)=>a+(x-mean)**2,0)/15/16);contrasts[[seq,key,a,b].join("/")]={mean,ci:[mean-2.131*se,mean+2.131*se],differences}
 }
 const gate={};for(const [seq,key,b,threshold] of [["recurring","returnEarly","compact_single",0],["mixed","returnEarly","compact_single",0],["novel","accuracy","compact_single",-.01],["stable","accuracy","compact_single",-.01],["mixed","accuracy","compact_single",0],["recurring","returnEarly","compact_sham",0]]){const k=[seq,key,"compact_hard",b].join("/");gate[k]=contrasts[k].ci[0]>threshold}
 return{rows,summary,contrasts,gate,promote:Object.values(gate).every(Boolean),episodes:rows.reduce((s,r)=>s+r.n,0)}
}
console.log(JSON.stringify(life31()));
